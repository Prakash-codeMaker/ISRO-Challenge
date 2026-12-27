# ORBITAL native Hypatia/ns-3 execution branch

This is an isolated execution branch created from `main` in the public `ISRO-Challenge` repository. No files on `main` are changed and no pull request or deployment is created.

A push to this branch starts the native paired-run workflow. It reconstructs the pinned runner package, builds the Ubuntu 20.04 image containing the exact Hypatia and basic-sim commits, builds Hypatia's bundled ns-3.31 simulator, generates the short Starlink-550 input dataset, then attempts the baseline and one-ISL-outage TCP trials.

The workflow stores build logs, simulator logs, route audits, raw ns-3 CSV files, comparison JSON, and the execution manifest in a GitHub Actions artifact, including diagnostics if a step fails.

The repository is public, so standard GitHub-hosted runners are free for this workflow. No paid compute, GPU rental, private token, deployment or external API key is used. See GitHub's public-runner billing rules: https://docs.github.com/en/actions/concepts/billing-and-usage

Important: the run is considered native only when the pinned ns-3 executable actually completes and the output files are generated. The local packet-engine results are not substituted for ns-3 output.
