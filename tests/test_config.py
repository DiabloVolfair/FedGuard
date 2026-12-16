"""Phase 0 tests: the config loads and the project layout exists."""

from fedguard.config import CONFIG, PROJECT_ROOT


def test_config_defaults_are_sane():
    assert CONFIG.fl.num_banks >= 2
    assert CONFIG.fl.num_rounds >= 1
    assert CONFIG.fl.strategy in {"fedavg", "fedprox"}
    assert CONFIG.fl.partition in {"iid", "non_iid"}
    assert 0 < CONFIG.fl.test_fraction < 1


def test_db_url_and_password_hidden():
    assert CONFIG.db.url.startswith("postgresql+psycopg2://")
    assert CONFIG.summary()["db"]["password"] == "***"


def test_project_folders_exist():
    for folder in ["fedguard/data", "fedguard/client", "fedguard/server", "fedguard/privacy",
                   "fedguard/defense", "api", "dashboard", "data/raw", "docs/uml"]:
        assert (PROJECT_ROOT / folder).is_dir(), folder
