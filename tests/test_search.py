"""Offline place search. Synthetic entries (a few hexes near Ankara / Şanlıurfa), NOT real data."""
import h3
import pandas as pd

from gapmap.search import build_index, fold, search


def _index():
    a = h3.latlng_to_cell(39.93, 32.85, 8)
    b = h3.latlng_to_cell(37.75, 39.32, 8)
    fine = pd.DataFrame({"h3": [a, b], "population": [5000.0, 800.0], "province": ["Ankara", "Şanlıurfa"],
                         "district": ["Çankaya", "Siverek"]})
    provinces = [{"name": "Şanlıurfa", "people": 2_200_000, "bbox": [36.7, 36.7, 41.3, 38.0]},
                 {"name": "Ankara", "people": 5_800_000, "bbox": [30.8, 38.6, 34.1, 40.7]}]
    districts = [{"key": "sanliurfa/siverek", "name": "Siverek", "province": "Şanlıurfa", "people": 277_000,
                  "bbox": [38.9, 37.2, 39.8, 38.0]}]
    pts = pd.DataFrame({"cat": ["town", "school", "village", "peak", "village"],
                        "name": ["Siverek", "Siverek Lisesi", "Kızılcaören", "Siverek Tepe", ""],
                        "lat": [37.75, 37.75, 39.93, 37.7, 39.9], "lon": [39.32, 39.32, 32.85, 39.3, 32.8]})
    return build_index(fine, provinces, districts, pts)


def test_fold_ignores_turkish_letters_case_and_punctuation():
    assert fold("ŞANLIURFA") == fold("Şanlıurfa") == "sanliurfa"
    assert fold("İstanbul") == "istanbul" and fold("Kızılcaören-Köyü") == "kizilcaoren koyu"


def test_ranking_and_types():
    idx = _index()
    assert set(idx["type"]) == {"province", "district", "town", "school", "village"}   # no peaks, no unnamed
    r = search(idx, "siverek")
    assert [x["type"] for x in r] == ["district", "town", "school"]
    assert r[0]["key"] == "sanliurfa/siverek" and r[0]["bbox"] == [38.9, 37.2, 39.8, 38.0]
    assert r[1]["sub"] == "Town · Siverek, Şanlıurfa" and r[1]["people"] == 800
    assert search(idx, "sanliurfa")[0]["name"] == "Şanlıurfa"
    assert search(idx, "kizilca")[0]["name"] == "Kızılcaören"                  # prefix, no Turkish letters
    assert search(idx, "lisesi")[0]["name"] == "Siverek Lisesi"                # word inside the name
    assert search(idx, "x") == [] and search(idx, "nothing here") == []


def test_coordinates_and_h3_ids():
    idx = _index()
    r = search(idx, "39.93, 32.85")
    assert r[0]["type"] == "coordinates" and r[0]["key"] == h3.latlng_to_cell(39.93, 32.85, 8)
    assert search(idx, "39.93 32.85")[0]["type"] == "coordinates"
    assert search(idx, "10.0, 10.0") == []                                       # far outside Türkiye
    cell = h3.latlng_to_cell(37.0, 35.3, 8)
    r = search(idx, cell.upper())
    assert r[0]["type"] == "hex" and r[0]["key"] == cell
