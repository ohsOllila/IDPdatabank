import yaml

from fairmd.idp.bmrb_metadata import (
    extract_entity_sequences_from_star,
    extract_spin_relaxation_experiment_ids_from_star,
    is_backbone_15n_measurement,
    match_spin_relaxation_experiments,
    spin_relaxation_types_explicitly_marked_15n,
)


STAR_EXPERIMENT_LOOPS = """
loop_
   _Heteronucl_T1_experiment.Experiment_ID
   _Heteronucl_T1_experiment.Experiment_name
   12 '2D 1H-15N HSQC-T1'
stop_

loop_
   _Heteronucl_T2_experiment.Experiment_ID
   _Heteronucl_T2_experiment.Experiment_name
   11 '2D 1H-15N HSQC-T2'
stop_

loop_
   _Heteronucl_NOE_experiment.Experiment_name
   _Heteronucl_NOE_experiment.Experiment_ID
   '2D 1H-15N HSQC-NOE' 13
stop_
"""


def test_extract_spin_relaxation_experiment_ids_from_star(tmp_path):
    star_file = tmp_path / "entry.str"
    star_file.write_text(STAR_EXPERIMENT_LOOPS)

    experiment_ids = extract_spin_relaxation_experiment_ids_from_star(star_file)

    assert experiment_ids == {
        "T1": ["12"],
        "T2": ["11"],
        "hetNOE": ["13"],
    }


def test_spin_metadata_is_matched_by_experiment_id():
    bmrb_experiments = [
        {"Experiment_ID": "11", "Name": "T2 metadata"},
        {"Experiment_ID": "12", "Name": "T1 metadata"},
        {"Experiment_ID": "13", "Name": "NOE metadata"},
        {"Experiment_ID": "99", "Name": "Unrelated experiment"},
    ]

    matches = match_spin_relaxation_experiments(
        bmrb_experiments,
        {"T1": ["12", "99"], "T2": ["11"], "hetNOE": ["13"]},
    )

    assert [item["Experiment_ID"] for item in matches["T1"]] == ["12", "99"]
    assert [item["Experiment_ID"] for item in matches["T2"]] == ["11"]
    assert [item["Experiment_ID"] for item in matches["hetNOE"]] == ["13"]


def test_global_experiment_list_is_used_when_relaxation_ids_are_missing(tmp_path):
    star_file = tmp_path / "legacy-entry.str"
    star_file.write_text(
        """
loop_
   _Experiment.ID
   _Experiment.Name
   1 '15N T1'
   2 '15N T2'
   3 '1H,15N NOE'
   4 'T1, T2, NOE'
stop_

loop_
   _Heteronucl_T1_experiment.Experiment_ID
   _Heteronucl_T1_experiment.Experiment_name
   . .
stop_
"""
    )

    experiment_ids = extract_spin_relaxation_experiment_ids_from_star(star_file)

    assert experiment_ids == {
        "T1": ["1", "4"],
        "T2": ["2", "4"],
        "hetNOE": ["3", "4"],
    }


def test_entity_sequences_support_inline_and_multiline_values():
    star_data = """
_Entity.Polymer_seq_one_letter_code LAAVSVDCSEYPKPACTL
_Entity.Polymer_seq_one_letter_code
;
EYRPLCGSDNKTYGNKCNFC
NAVVESNGTLTLSHFGKC
;
"""

    assert extract_entity_sequences_from_star(star_data) == [
        "LAAVSVDCSEYPKPACTL",
        "EYRPLCGSDNKTYGNKCNFCNAVVESNGTLTLSHFGKC",
    ]


def test_missing_atom_annotations_require_explicit_15n_experiment():
    star_data = """
loop_
   _Experiment.ID
   _Experiment.Name
   1 '15N T1'
   2 '15N T2'
   3 '1H,15N NOE'
stop_
"""

    assert spin_relaxation_types_explicitly_marked_15n(star_data) == {
        "T1",
        "T2",
        "hetNOE",
    }
    assert is_backbone_15n_measurement("N", "15")
    assert is_backbone_15n_measurement("N", ".")
    assert is_backbone_15n_measurement(".", "15")
    assert not is_backbone_15n_measurement(".", ".")
    assert is_backbone_15n_measurement(".", ".", allow_missing=True)
    assert not is_backbone_15n_measurement("C", ".", allow_missing=True)
    assert not is_backbone_15n_measurement(".", "13", allow_missing=True)


def test_additional_metadata_matches_are_stored_separately(tmp_path, monkeypatch):
    from fairmd.idp import protein_functions

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return [
                {"Experiment_ID": "5", "Name": "First T1 experiment"},
                {"Experiment_ID": "14", "Name": "Second T1 experiment"},
            ]

    monkeypatch.setattr(
        protein_functions.requests,
        "get",
        lambda *args, **kwargs: Response(),
    )
    monkeypatch.setattr(protein_functions, "NMLDB_EXP_PATH", str(tmp_path))

    protein_functions.get_spin_relaxation_conditions_from_BMRB(
        "27721",
        {"T1": ["5", "14"], "T2": [], "hetNOE": []},
    )

    metadata_path = tmp_path / "spin_relaxation" / "BMRBid27721"
    primary = yaml.safe_load((metadata_path / "T1_metadata.yaml").read_text())
    additional = yaml.safe_load(
        (metadata_path / "T1_metadata_experiment_14.yaml").read_text()
    )
    assert primary["Experiment_ID"] == "5"
    assert additional["Experiment_ID"] == "14"
