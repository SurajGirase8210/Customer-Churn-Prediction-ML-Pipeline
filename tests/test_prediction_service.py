
from scipy.sparse import csr_matrix

from backend.app.services import prediction_service


def test_transform_customer_converts_sparse_matrix(monkeypatch):
    """Verify sparse preprocessing output is converted to a dense DataFrame."""

    class MockPreprocessor:
        def transform(self, customer_df):
            return csr_matrix([[2.5]])

    monkeypatch.setattr(
        prediction_service,
        "preprocessor",
        MockPreprocessor(),
    )

    monkeypatch.setattr(
        prediction_service,
        "FEATURE_NAMES",
        ["test_feature"],
    )

    result = prediction_service.transform_customer(
        {"test_feature": 2.5}
    )

    assert result.shape == (1, 1)
    assert result.columns.tolist() == ["test_feature"]
    assert result.iloc[0, 0] == 2.5
