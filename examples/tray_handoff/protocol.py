"""A task-level ownership ledger, independent of simulator ground truth."""
class Handoff:
    def __init__(self, policy, issued_s, timeout_s, abort_after_s, task_id="tray-001"):
        self.policy, self.issued_s, self.timeout_s = policy, issued_s, timeout_s
        self.abort_after_s, self.task_id = abort_after_s, task_id
        self.confirmed = False
        self.released_s = None
        self.aborted = False
        self.events = []

    def receive(self, message, now):
        if message["task_id"] != self.task_id:
            self.events.append({"t": now, "event": "REJECT_WRONG_TASK_RECEIPT"})
            return
        if message["kind"] == "SUPPORT_COMMITTED" and not self.aborted:
            self.confirmed = True
            self.events.append({"t": now, "event": "SUPPORT_RECEIPT", "observed_s": message["observed_s"]})

    def update(self, now):
        if self.released_s is not None:
            return "TRANSFERRED"
        if now < self.issued_s:
            return "PRESENT TRAY"
        if self.aborted:
            return "ABORT: GIVER RETAINS"
        timeout = self.policy == "timeout" and now >= self.issued_s + self.timeout_s - 1e-8
        if self.confirmed or timeout:
            self.released_s = now
            self.events.append({"t": now, "event": "RELEASE", "reason": "SUPPORT_RECEIPT" if self.confirmed else "TIMEOUT"})
            return "RELEASE"
        if now >= self.issued_s + self.abort_after_s - 1e-8:
            self.aborted = True
            self.events.append({"t": now, "event": "ABORT_NO_SUPPORT_RECEIPT"})
            return "ABORT: GIVER RETAINS"
        return "HOLD: SUPPORT UNRESOLVED"
