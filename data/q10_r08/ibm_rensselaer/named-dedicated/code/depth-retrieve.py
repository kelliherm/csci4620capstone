from pqk_common import configure_threads, parse_args

if __name__ == "__main__":
    configure_threads()
    # Help works even if Qiskit is not installed yet.
    import sys

    if "--help" in sys.argv or "-h" in sys.argv:
        parse_args("retrieve", tutorial=False)
    from pqk_retrieve import main

    main(tutorial=False)
