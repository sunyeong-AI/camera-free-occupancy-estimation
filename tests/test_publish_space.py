import ast

from occupancy.data import PROJECT_ROOT
from occupancy.publish_space import APP_FILES, SPACE_FILES

# Names that need Python 3.11; the free Gradio Space runs Python 3.10.
PYTHON_311_ONLY = {"hashlib.file_digest", "datetime.UTC"}


def _imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def test_space_files_exist():
    for name in APP_FILES + [local for local, _ in SPACE_FILES]:
        assert (PROJECT_ROOT / name).is_file(), name


def test_space_app_needs_no_training_code():
    # The Space installs no torch and gets no training modules.
    uploaded = {name.removesuffix(".py").replace("/", ".") for name in APP_FILES}
    for name in APP_FILES:
        if not name.endswith(".py"):
            continue
        for module in _imports(PROJECT_ROOT / name):
            assert module != "torch", name
            assert module not in PYTHON_311_ONLY, f"{name} imports {module}"
            if module.startswith("occupancy."):
                # "occupancy.predictor" and "occupancy.predictor.load_predictor"
                assert any(
                    module == u or module.startswith(u + ".") for u in uploaded
                ), f"{name} imports {module}"
