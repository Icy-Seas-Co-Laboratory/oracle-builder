"""Desktop-only supervision helpers.

The package deliberately owns a local runtime through an authenticated loopback
control endpoint.  It is not part of the orchestrator's remote worker protocol.
"""
