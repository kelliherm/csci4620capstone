from pqk_common import configure_threads, parse_args, experiment_path

if __name__ == "__main__":
    configure_threads()
    # Help works even if Qiskit is not installed yet.
    import sys

    if "--help" in sys.argv or "-h" in sys.argv:
        parse_args("submit", tutorial=False)
    if "--dry-plan" in sys.argv:
        args = parse_args("submit", tutorial=False)
        print(
            f"Configurations: {len(args.qubits) * len(args.reps)}; planned jobs: {len(args.qubits) * len(args.reps) * (1 if args.demo_only else 246 + int(args.include_demo))}; no IBM connection or submission"
        )
        for n in args.qubits:
            for r in args.reps:
                print(experiment_path(args, n, r))
        sys.exit(0)
    from pqk_submit import main

    main(tutorial=False)
