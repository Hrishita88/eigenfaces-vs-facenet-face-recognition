import os, glob

root = os.path.join(os.path.dirname(__file__), "..")

def test_all_scripts_compile():
    scripts = glob.glob(os.path.join(root, "*.py"))
    assert len(scripts) >= 8
    for f in scripts:
        compile(open(f, encoding="utf-8").read(), f, "exec")   # raises if there is a syntax error

def test_requirements_are_pinned():
    for name in ["requirements.txt", "requirements_facenet.txt"]:
        for line in open(os.path.join(root, name)):
            line = line.strip()
            if line and not line.startswith("#"):
                assert "==" in line, name + ": " + line

def test_big_and_private_files_are_ignored():
    ignored = open(os.path.join(root, ".gitignore")).read()
    for pattern in ["dataset/", "*.joblib", "*.npz"]:
        assert pattern in ignored
