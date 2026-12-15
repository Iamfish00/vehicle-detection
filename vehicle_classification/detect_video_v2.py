"""Compatibility entry point. See detect.py for the shared CLI."""

if __name__ == "__main__":
    if __package__:
        from .detect import ROOT, main
    else:
        from detect import ROOT, main

    main(ROOT / "test_files", default_scope="transport")
