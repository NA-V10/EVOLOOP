# Toy tasks (Milestone 1)

Three tiny repositories for end-to-end runtime tests: an off-by-one fix (`ranges`), a missing function
(`textstats`), and a wrong exception type (`inventory`). `checks/` holds a hidden check per task. It is **not
sealed**: these tasks exist to test the runtime, never to measure learning, and they are not part of any benchmark
split. Task specs are in `tasks.yaml`. Each `commit` is the repository's tree digest (`evoloop.runtime.repos`).
