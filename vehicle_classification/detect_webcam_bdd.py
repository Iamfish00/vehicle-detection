"""Compatibility entry point. See detect.py for the shared CLI."""

if __name__ == "__main__":
    if __package__:
        from .detect import local_model, main
    else:
        from detect import local_model, main

    main("0", default_model=local_model("bdd100k_train"), default_scope="all")
