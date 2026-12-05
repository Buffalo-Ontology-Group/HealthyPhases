import pytest

from phases_v2.disagreements.citations import (
    AUTHOR_ONLY,
    AUTHOR_YEAR,
    EMPTY,
    NUMBERED,
    Reference,
    citations_in,
    first_author_matches,
    fold,
    matching_works,
    parse_citation,
)


@pytest.mark.parametrize(
    "text, references",
    [
        # As the `arguments` rows of production write them (2026-12-05).
        ("Pauly et al., 2018", [("Pauly", 2018)]),
        ("Trevarthen, 2014", [("Trevarthen", 2014)]),
        ("Kahn and Antonucci 1980", [("Kahn", 1980)]),
        ("Simard, J., & Volicer, L. (2020)", [("Simard", 2020)]),
        (
            "Nejati, V., Peyvandi, A., Nazari, N., & Abadi, F. (2024)",
            [("Nejati", 2024)],
        ),
        ("(van Deurzen, 1999b, p. 232)", [("van Deurzen", 1999)]),
        ("Dias et al., 2015; Garity, 1997", [("Dias", 2015), ("Garity", 1997)]),
        (
            "(Cacioppo & Hawkley, 2009; O’luanaigh et al., 2012)",
            [("Cacioppo", 2009), ("O’luanaigh", 2012)],
        ),
        ("Rodríguez-Blázquez et al., 2021", [("Rodríguez-Blázquez", 2021)]),
        # Other ways of writing one.
        ("Smith et al. (2010)", [("Smith", 2010)]),
        ("(e.g., Smith & Lee, 2010)", [("Smith", 2010)]),
        ("see also de Jong, 2001", [("de Jong", 2001)]),
        ("As shown by Smith et al. (2010)", [("Smith", 2010)]),
        ("Smith, 2010, 2012", [("Smith", 2010), ("Smith", 2012)]),
        ("Smith 2010; Smith 2010", [("Smith", 2010)]),
        ("Martin RA, Puhlik-Doris P, Larsen G. 2003", [("Martin", 2003)]),
        ("Österlind J., Ternestedt D.M., 2016", [("Österlind", 2016)]),
        ("Yang X. F. et al., 2020", [("Yang", 2020)]),
        ("Brakes P. 2019", [("Brakes", 2019)]),
        ("Pauly, T.; Lay, J.C.; Hoppmann, C.A. (2017)", [("Pauly", 2017)]),
        (
            "Gosling et al. (2005), Giorgi et al. (2007), Sobh & Belk (2011)",
            [("Gosling", 2005), ("Giorgi", 2007), ("Sobh", 2011)],
        ),
    ],
)
def test_author_year_citations_give_the_first_author_and_the_year(text, references):
    citation = parse_citation(text)
    assert citation.kind == AUTHOR_YEAR
    assert citation.references == tuple(Reference(*r) for r in references)


@pytest.mark.parametrize(
    "text, kind",
    [
        ("[27]", NUMBERED),
        ("[27][,][28]", NUMBERED),
        ("12, 13", NUMBERED),
        ("Archbell et al. (38)", NUMBERED),
        ("Qu et al [19]", NUMBERED),
        ("Smith et al.", AUTHOR_ONLY),
        ("Arokiasamy, P.; Uttamacharya, U.; Guo, Y.", AUTHOR_ONLY),
        ("WHO", AUTHOR_ONLY),
        ("previous research", EMPTY),
        ("", EMPTY),
        (None, EMPTY),
        ("J., 2010", EMPTY),
    ],
)
def test_other_citations_name_no_reference(text, kind):
    citation = parse_citation(text)
    assert (citation.kind, citation.references) == (kind, ())


def test_citations_written_in_a_quote():
    assert (
        citations_in("Being alone can of course induce loneliness[27][,][28]")
        == "[27][,][28]"
    )
    assert (
        citations_in("Solitude helps (Smith et al., 2010), as Lee (2012) found.")
        == "(Smith et al., 2010); Lee (2012)"
    )
    assert citations_in("Solitude helps rest (n = 30).") is None
    # A year with no name just before it is not a citation.
    assert citations_in("A large sample (N=1850) answered.") is None
    assert citations_in("At follow-up (Wave 2, 2016) it held (in 2018).") is None
    assert (
        citations_in("It held (Simard, J., & Volicer, L. 2020) and (O’Brien, 2001a).")
        == "(Simard, J., & Volicer, L. 2020); (O’Brien, 2001a)"
    )
    assert (
        citations_in("Lee and Kim (2012, p. 4) found it.") == "Lee and Kim (2012, p. 4)"
    )
    assert citations_in(None) is None


def test_surnames_match_display_names_without_accents_or_apostrophes():
    assert fold("O’Luanaigh") == fold("O'luanaigh") == "oluanaigh"
    assert fold("Rodríguez-Blázquez") == "rodriguez blazquez"
    assert first_author_matches("O’luanaigh", "Cian O'Luanaigh")
    assert first_author_matches("van Deurzen", "Emmy van Deurzen")
    assert first_author_matches("van Deurzen", "van Deurzen, Emmy")
    assert first_author_matches("Smith", "SMITH")
    assert not first_author_matches("Smith", "Ann Smithson")
    assert not first_author_matches("Smith", "Smith Jones")
    assert not first_author_matches("", "Ann Smith")


def test_matching_works_compares_the_first_author_and_the_year():
    works = [
        {
            "work_id": "W1",
            "publication_year": 2010,
            "authorships": [{"name": "Ann Smith"}],
        },
        {
            "work_id": "W2",
            "publication_year": 2010,
            "authorships": [{"name": "Bo Lee"}, {"name": "Ann Smith"}],
        },
        {
            "work_id": "W3",
            "publication_year": 2011,
            "authorships": [{"name": "Ann Smith"}],
        },
        {"work_id": "W4", "publication_year": 2010, "authorships": []},
    ]
    found = matching_works(Reference("Smith", 2010), works)
    assert [w["work_id"] for w in found] == ["W1"]
    assert matching_works(Reference("Lee", 2012), works) == []


def test_a_yearless_et_al_citation_does_not_lend_its_name_to_the_next_one():
    assert parse_citation("Smith et al.; Jones, 2010").references == (
        Reference("Jones", 2010),
    )
