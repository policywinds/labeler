# Copyright 2026 Kernelcraft LLC (PolicyWinds)
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from policywinds_labeler import label, prefilter


def test_quote_verification_is_verbatim_modulo_whitespace():
    text = "SECTION 1. A person may not\n   transfer a firearm to a person younger than 21."
    ok, bad = {"quote": "may not transfer a firearm"}, {"quote": "may not sell a firearm"}
    label.verify_quotes([ok, bad], text)
    assert ok["quote_ok"] and not bad["quote_ok"]


def test_quote_verification_ignores_line_numbers_and_punctuation():
    text = "1 A person may not sell a\n2 firearm to a \u201cminor\u201d under this sec-\n3 tion."
    t = {"quote": 'A person may not sell a firearm to a "minor"'}
    label.verify_quotes([t], text)
    assert t["quote_ok"]


def test_dedupe_keeps_highest_confidence():
    out = label.dedupe([{"tag": "a/b", "confidence": 0.5}, {"tag": "a/b", "confidence": 0.9}])
    assert out == [{"tag": "a/b", "confidence": 0.9}]


def test_quote_check_survives_words_split_across_printed_lines():
    text = (
        "     1  gender affirming care means a range of social, psychological, behav-\n"
        "     2  ioral, and medical interventions designed to support a child"
    )
    t = label.verify_quotes([{"quote": "social, psychological, behavioral, and medical interventions designed"}], text)
    assert t[0]["quote_ok"]
    assert not label.verify_quotes([{"quote": "behavioral and surgical interventions"}], text)[0]["quote_ok"]


def test_custody_exclusions_and_keyword_guard():
    assert "custody-support" not in prefilter.score("State correctional facilities; visitation policies for inmates.")
    assert "custody-support" in prefilter.score("Grandparent; petition for visitation rights with a minor child.")
    tags = [{"tag": "custody-support/other"}, {"tag": "firearms/carry"}]
    assert [t["tag"] for t in label.keyword_guard(tags, {"firearms": 1})] == ["firearms/carry"]
    assert len(label.keyword_guard(tags, {"firearms": 1, "custody-support": 2})) == 2


def test_stray_foreign_script_detection():
    from types import SimpleNamespace as NS

    def res(rationale, effect, summary=""):
        return NS(rationale=rationale, summary=summary, topics=[NS(axis_effect=effect)])

    assert label.has_stray_text(res("ok", "protecting parents from不利 rulings"))
    assert label.has_stray_text(res("Расширяет", "ok"))
    assert label.has_stray_text(res("ok", "ok", "Закон об оружии"))
    assert not label.has_stray_text(res("Señor José's bill — “quotes” and café", "§ 46.05 – fine"))


TX_REPEAL = (
    "SECTION 2. (a) A physician commits a prohibited practice if that person: (15) [deleted: performs an abortion "
    "on an unemancipated minor without the written consent of the child's parent;] [deleted: (20) otherwise "
    "performs an abortion on an unemancipated minor in violation of Chapter 33, Family Code;] SECTION 9. The "
    "following provisions are repealed: (1) Section 30.022, Civil Practice and Remedies Code; (2) Subchapter L, "
    "Chapter 74, Civil Practice and Remedies Code; (11) Chapter 170A, Health and Safety Code; SECTION 10. This Act "
    "takes effect September 1, 2027. BE IT ENACTED BY THE LEGISLATURE OF THE STATE OF TEXAS: SECTION 1."
)


def test_quote_check_accepts_list_heading_with_one_item_and_merged_strikeouts():
    quotes = {
        "list item": "The following provisions are repealed: (11) Chapter 170A, Health and Safety Code;",
        "merged strike-outs": "[deleted: (19) performs an abortion on an unemancipated minor without the written "
        "consent of the child's parent; (20) otherwise performs an abortion on an unemancipated minor]",
        "item not in list": "The following provisions are repealed: (3) Chapter 999, Penal Code of Mars;",
        "heading without a list": "BE IT ENACTED BY THE LEGISLATURE OF THE STATE OF TEXAS: (11) Chapter 170A, "
        "Health and Safety Code;",
        "invented deletion": "[deleted: (19) performs an abortion on any person at all whenever they ask]",
    }
    got = {k: label.verify_quotes([{"quote": q}], TX_REPEAL)[0]["quote_ok"] for k, q in quotes.items()}
    assert got == {"list item": True, "merged strike-outs": True, "item not in list": False,
                   "heading without a list": False, "invented deletion": False}  # fmt: skip


def test_system_prompt_is_byte_stable():
    assert label.system_prompt() == label.system_prompt()


def test_short_citation_quotes_match_with_their_numbers():
    # TX HB 948 and HB 126 (2027): repeal-list items whose words are mostly section numbers
    text = (
        "SECTION 9. The following provisions are repealed: (1) Section 30.022, Civil Practice and Remedies Code; "
        "(2) Section 311.036, Government Code; (3) Chapter 170A, Health and Safety Code; (4) Chapter 33, Family Code;"
    )

    def ok(q):
        return label.verify_quotes([{"quote": q}], text)[0]["quote_ok"]

    assert ok("(2) Section 311.036, Government Code;")
    assert ok("(4) Chapter 33, Family Code;")
    assert not ok("(2) Section 311.035, Government Code;")  # a different section must not pass
    assert not ok("(5) Chapter 33, Family Code;")  # nor a different list number
    assert not ok("Chapter 33")  # still too short to count


def test_quotes_joined_with_an_ellipsis_need_every_piece_in_order():
    text = (
        "Section 3. Section 286.311, Florida Statutes, is repealed. Section 4. Section 409.908 is amended. "
        "Reimbursement.—The agency shall provide reimbursement to providers for covered services."
    )

    def ok(q):
        return label.verify_quotes([{"quote": q}], text)[0]["quote_ok"]

    assert ok("Section 286.311, Florida Statutes, is repealed. ... The agency shall provide reimbursement to providers")
    assert ok("Section 286.311, Florida Statutes, is repealed… The agency shall provide reimbursement to providers")
    assert not ok(
        "The agency shall provide reimbursement to providers ... Section 286.311, Florida Statutes, is repealed."
    )
    assert not ok(
        "Section 286.311, Florida Statutes, is repealed. ... The agency shall deny reimbursement to providers"
    )
    assert not ok("Section 286.311, Florida Statutes, is repealed. ... covered services")  # piece too short


def test_ellipsis_quote_pieces_keep_their_numbers():
    # norm() drops standalone 1-3 digit numbers (PDF line numbers), so a joined quote's numbers went unchecked:
    # "(99) Chapter 999" passed against a list that has no item 99 (found 2026-12-26 on TX HB 126 2027)
    text = (
        "SECTION 9. The following provisions are repealed: (1) Section 30.022, Civil Practice and Remedies Code; "
        "(30) Subchapters C, D, E, F, G, and H, Chapter 171, Health and Safety Code; (33) Chapter 245, Health and "
        "Safety Code; (34) Section 285.202, Health and Safety Code;"
    )

    def ok(q, t=text):
        return label.verify_quotes([{"quote": q}], t)[0]["quote_ok"]

    assert ok("The following provisions are repealed: ... (33) Chapter 245, Health and Safety Code;")
    assert not ok("The following provisions are repealed: ... (99) Chapter 999, Health and Safety Code;")
    assert not ok("The following provisions are repealed: ... (33) Chapter 246, Health and Safety Code;")
    fl = "Section 286.311, Florida Statutes, is repealed. Section 4. Section 409.908 is amended. The agency shall pay."
    assert ok("Section 286.311, Florida Statutes, is repealed. ... Section 409.908 is amended. The agency", fl)
    assert not ok("Section 286.399, Florida Statutes, is repealed. ... Section 409.908 is amended. The agency", fl)
    # printed bills put line numbers at line starts, inside a quoted passage: those still pass
    numbered = ("12 The following provisions are repealed: (33) Chapter\n13 245, Health and Safety Code; and the\n"
                "14 department shall adopt rules under Section 32.005 of this code.")  # fmt: skip
    assert ok("The following provisions are repealed: (33) Chapter 245, Health ... the department shall adopt rules "
              "under Section 32.005 of this code.", numbered)  # fmt: skip
    # New York splits words across numbered lines ("subdivi-" / "29 sion"); the model quotes them whole
    ny = ("26 21. Registration. (a) An owner of a weapon defined in section 265.00 of this chapter, possessed before\n"
          "27 the effective date of this subdivi-\n28 sion, must apply. (b) Each owner shall pay a fee of\n"
          "29 twenty-five dollars under section 400.00.")  # fmt: skip
    assert ok("An owner of a weapon defined in section 265.00 of this chapter, possessed before the effective date of "
              "this subdivision, must apply. ... Each owner shall pay a fee of twenty-five dollars under section "
              "400.00.", ny)  # fmt: skip
    assert not ok("An owner of a weapon defined in section 265.01 of this chapter, possessed before the effective date "
                  "of this subdivision, must apply. ... Each owner shall pay a fee of twenty-five dollars", ny)  # fmt: skip
