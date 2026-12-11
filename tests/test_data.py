import pandas as pd
import pytest

from pm.config import FAILURE_MODE_COLUMNS, ID_COLUMNS
from pm.data import DataValidationError, load, validate
from pm.features import add_engineered, make_X


def test_load_renames_and_reports(csv_path, raw_df):
    df, report = load(csv_path)
    assert "air_temp_k" in df.columns and "Air temperature [K]" not in df.columns
    assert report.rows == len(raw_df)
    assert report.failures == int(raw_df["Machine failure"].sum())
    assert 0 < report.failure_rate < 1


def test_missing_column_is_rejected(raw_df):
    with pytest.raises(DataValidationError, match="missing columns"):
        validate(raw_df.drop(columns=["Torque [Nm]"]))


def test_missing_value_is_rejected(raw_df):
    raw_df.loc[3, "Torque [Nm]"] = None
    with pytest.raises(DataValidationError, match="missing values"):
        validate(raw_df)


def test_impossible_value_is_rejected(raw_df):
    raw_df.loc[0, "Rotational speed [rpm]"] = -10
    with pytest.raises(DataValidationError, match="rotational_speed_rpm"):
        validate(raw_df)


def test_unknown_type_is_rejected(raw_df):
    raw_df.loc[0, "Type"] = "X"
    with pytest.raises(DataValidationError, match="unknown product types"):
        validate(raw_df)


def test_label_mode_mismatch_is_reported_not_rejected(raw_df):
    raw_df.loc[0, ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]] = [1, 0, 0, 0, 0, 0]
    _, report = validate(raw_df)
    assert report.label_without_mode >= 1
    assert report.notes


def test_model_inputs_never_include_ids_or_failure_modes(csv_path):
    df, _ = load(csv_path)
    for engineered in (False, True):
        X = make_X(df, engineered)
        assert not set(X.columns) & set(ID_COLUMNS + FAILURE_MODE_COLUMNS + ["machine_failure"])


def test_engineered_features():
    df = pd.DataFrame(
        {
            "air_temp_k": [300.0],
            "process_temp_k": [310.5],
            "rotational_speed_rpm": [1500],
            "torque_nm": [40.0],
            "tool_wear_min": [100],
        }
    )
    out = add_engineered(df)
    assert out.loc[0, "temp_diff_k"] == pytest.approx(10.5)
    assert out.loc[0, "power_w"] == pytest.approx(40 * 1500 * 2 * 3.141592653589793 / 60)
    assert out.loc[0, "strain_nm_min"] == pytest.approx(4000)


def test_byte_order_mark_is_handled(tmp_path, raw_df):
    path = tmp_path / "bom.csv"
    path.write_bytes(b"\xef\xbb\xbf" + raw_df.to_csv(index=False).encode())
    df, _ = load(path)
    assert "udi" in df.columns
