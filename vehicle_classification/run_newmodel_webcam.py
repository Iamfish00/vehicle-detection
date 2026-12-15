"""Compatibility entry point. See detect.py for the shared CLI."""

if __name__ == "__main__":
    if __package__:
        from .detect import main
    else:
        from detect import main

    main("0")
