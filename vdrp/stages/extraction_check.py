def check_completeness(state: RunState) -> AuditReport:
    """Run completeness gap check on the current state.

    Evaluates whether the extracted PaperSpec has all required information
    for downstream code generation and sandbox execution.

    Returns an AuditReport with findings and a 'clean' flag.
    """
    fields: List[Field] = []
    if state.paper and "fields" in state.paper:
        fields = state.paper["fields"]

    spec: PaperSpec = state.spec or PaperSpec(
        task="", dataset="", preprocessing="", split="",
        model="", hyperparameters={}, seed=42, metric=""
    )

    findings: List[AuditFinding] = []
    task_type = _classify_task(spec)

    required = REQUIRED_FIELDS.get(task_type, [])

    # Check required fields - a field is "present" if its value was extracted
    # Use the same logic as extract_spec: value extraction determines presence
    present_fields: set[str] = set()
    for name in required:
        value = _extract_field_value(fields, name)
        if value is not None:
            present_fields.add(name)

    # Report missing fields (those not present in the extracted values)
    for name in required:
        if name not in present_fields:
            findings.append(
                AuditFinding(
                    rule="missing_required_field",
                    severity="important",
                    file="extraction.py",
                    line=0,
                    explanation=f"Required field '{name}' is missing from the paper",
                )
            )

    # Check for split consistency
    if spec.split and spec.split.lower() not in {"train", "test", "train/test", "trainval"}:
        findings.append(
            AuditFinding(
                rule="invalid_split",
                severity="warning",
                file="extraction.py",
                line=0,
                explanation=f"Split '{spec.split}' is not a recognized format",
            )
        )

    # Check metric is set
    if not spec.metric:
        findings.append(
            AuditFinding(
                rule="missing_metric",
                severity="important",
                file="extraction.py",
                line=0,
                explanation="No metric specified in the paper specification",
            )
        )

    # Check seed is set
    if spec.seed <= 0:
        findings.append(
            AuditFinding(
                rule="missing_seed",
                severity="important",
                file="extraction.py",
                line=0,
                explanation="Seed value not properly set",
            )
        )

    # Note: fields with quotes but extracted values are NOT counted as missing
    # (the value extraction above already handles this)

    clean = len([f for f in findings if f.severity in ("important", "warning")]) == 0

    audit_report = AuditReport(
        findings=findings,
        clean=clean,
    )

    # Update state
    state.audit_report = audit_report
    state.error = None

    return audit_report
