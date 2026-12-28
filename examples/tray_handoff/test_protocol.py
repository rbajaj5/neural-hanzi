import unittest
from protocol import Handoff


class ProtocolTests(unittest.TestCase):
    def make(self, policy="queue_aware"):
        return Handoff(policy, 2.5, 1.8, 6.)

    def message(self, task="tray-001"):
        return {"task_id":task,"kind":"SUPPORT_COMMITTED","observed_s":3.8}

    def test_timeout_is_explicit_unsafe_baseline(self):
        c = self.make("timeout")
        self.assertEqual(c.update(4.3), "RELEASE")
        self.assertFalse(c.confirmed)

    def test_elapsed_time_does_not_release_queue(self):
        c = self.make()
        for t in (2.5,4.3,8.4):
            c.update(t)
            self.assertIsNone(c.released_s)

    def test_task_identity_matters(self):
        c = self.make()
        c.receive(self.message("old-tray"),4.)
        self.assertFalse(c.confirmed)
        self.assertNotEqual(c.update(4.3),"RELEASE")

    def test_receipt_releases_and_duplicates_do_not_repeat_release(self):
        c = self.make()
        c.receive(self.message(),4.)
        self.assertEqual(c.update(4.),"RELEASE")
        c.receive(self.message(),5.)
        self.assertEqual(c.update(5.),"TRANSFERRED")
        self.assertEqual(len([e for e in c.events if e["event"]=="RELEASE"]),1)

    def test_late_receipt_has_waiting_cost(self):
        c = self.make()
        c.update(5.)
        self.assertIsNone(c.released_s)
        c.receive(self.message(),6.)
        c.update(6.)
        self.assertEqual(c.released_s,6.)

    def test_abort_retains_tray_even_with_late_receipt(self):
        c = self.make()
        self.assertEqual(c.update(8.5),"ABORT: GIVER RETAINS")
        c.receive(self.message(),9.)
        c.update(9.)
        self.assertIsNone(c.released_s)


if __name__ == "__main__":
    unittest.main()
