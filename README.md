# VDRP Research Project 
# VDRP Research Project

## Overview

VDRP is a research prototype for evaluating the reproducibility
and implementation consistency of machine learning research papers.

The project includes tools for extracting experimental specifications,
generating implementation code, executing experiments, auditing
results, and producing reproducibility verdicts.

## Research Objectives

The primary objectives of this project are:

1. Extract implementation requirements from research papers.
2. Generate executable machine learning implementations.
3. Execute generated code in a controlled environment.
4. Compare experimental behavior with extracted specifications.
5. Identify implementation inconsistencies.
6. Evaluate the reliability of the proposed workflow.

## Project Structure

- `vdrp/` - Core VDRP implementation.
- `vdrp/stages/` - Processing stages.
- `vdrp/llm/` - Language model integration.
- `sandbox/` - Controlled execution environment.
- `experiments/` - Experiment scripts and evaluation resources.
- `experiments/results/E2/` - E2 experimental results.
- `experiments/results/E3/` - E3 experimental results.
- `experiments/results/E4/` - E4 experimental results.
- `experiments/results/E5/` - E5 experimental results.
- `tests/` - Automated tests.
- `generated/` - Generated implementation files.
- `vdrp_setup_kit/` - Demonstration and setup resources.
- `app.py` - Application entry point.
- `requirements.txt` - Python dependencies.

## Installation

### Requirements

- Python
- pip
- Git
- Docker, if required for sandbox execution

### Clone the Repository

```bash
git clone https://github.com/vimasaha-571404965/VDRP-Research-Project.git
```

```bash
cd VDRP-Research-Project
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Configure Environment Variables

Refer to `.env.example` for the expected configuration variables.

Create a local `.env` file and provide the necessary credentials.

Never commit actual API keys or other secrets.

## Running the Project

The repository includes a Python application entry point:

```bash
python app.py
```

The project also includes a Python package entry point:

```bash
python -m vdrp
```

Refer to `PROJECT_GUIDE.md` for additional implementation guidance.

Note: Execution requirements and supported commands should be
verified against the current project configuration.

## Experiments

### E2: Experimental Evaluation

Related files:

- `experiments/calculate_e2.py`
- `experiments/results/E2/`

The E2 directory contains comparison files, reviewed specifications,
predictions, and statistical outputs.

### E3: Audit Evaluation

Related files:

- `experiments/run_e3.py`
- `experiments/results/E3/`

The E3 directory contains evaluation scripts, audit outputs,
and experimental results.

### E4: Controlled Configuration Evaluation

Related files:

- `experiments/run_e4.py`
- `experiments/run_e4_controlled.py`
- `experiments/results/E4/`

The experiment includes configurations for:

- Full VDRP
- No Audit
- No Evidence
- No Repair

The recorded runs include inconsistent verdicts, an implementation
failure, and an API service error.

These outcomes should not be interpreted as successful
reproduction of the evaluated research.

### E5: Generalization Evaluation

Related files:

- `experiments/run_e5.py`
- `experiments/results/E5/`

The E5 directory contains paper-group assignments, pilot-run
records, and an experimental summary.

The available project status previously identified E5 formal
generalization as incomplete.

Therefore, generalization claims require further validation.

## Testing

The project includes automated tests in the `tests/` directory.

Run:

```bash
python -m pytest tests/
```

Test execution and passing status are not guaranteed by the
presence of test files.

## Reproducibility

Researchers attempting to reproduce the experiments should:

1. Install the required dependencies.
2. Configure the required environment variables.
3. Prepare datasets according to the experiment configurations.
4. Review the experimental scripts.
5. Execute the appropriate experiments.
6. Compare outputs with the recorded results.
7. Document failures, deviations, and environmental differences.

## Limitations

- Some experimental runs produced inconsistent verdicts.
- Certain configurations encountered implementation failures.
- API availability affected at least one E4 execution.
- Formal E5 generalization remains incomplete.
- Reproducibility depends on the availability of required
  datasets, services, and execution environments.

## Research Status

This repository contains a research implementation and
experimental artifacts.

The presence of code and experimental outputs does not imply
that all experiments have passed or that all research claims
have been independently validated.

## Security

Do not commit API keys, access tokens, passwords, or
other sensitive credentials.

Use local environment variables for private configuration.

## License

No license has been specified for this repository.
