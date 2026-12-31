import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from viewer_memory import ViewerMemoryStore


class ViewerMemoryTests(unittest.TestCase):
    def test_chat_gifts_and_turns_survive_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "viewer_memory.json"
            memory = ViewerMemoryStore(path, max_messages=2, max_turns=2)
            memory.observe_chat("ece", "Ece", "ilk mesaj")
            memory.observe_chat("ece", "Ece", "ikinci mesaj")
            memory.observe_gift("ece", "Ece", "Gül", 3, 15)
            memory.observe_reply("ece", "Ece", "Adım ne?", "Adın Ece.")

            restored = ViewerMemoryStore(path)
            profile = restored.profile("ece")
            self.assertEqual(profile["name"], "Ece")
            self.assertEqual(profile["gift_count"], 3)
            self.assertEqual(profile["gift_coins"], 15)
            self.assertTrue(restored.is_returning_gifter("ece"))
            self.assertEqual(
                restored.recent_messages("ece"), ["ilk mesaj", "ikinci mesaj"]
            )
            self.assertEqual(
                restored.recent_turns("ece"),
                [{"prompt": "Adım ne?", "reply": "Adın Ece."}],
            )

    def test_history_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = ViewerMemoryStore(
                Path(directory) / "memory.json", max_messages=2, max_turns=2
            )
            for index in range(4):
                memory.observe_chat("a", "A", f"message {index}")
                memory.observe_reply("a", "A", f"prompt {index}", f"reply {index}")
            profile = memory.profile("a")
            self.assertEqual(len(profile["messages"]), 2)
            self.assertEqual(len(profile["turns"]), 2)
            self.assertEqual(profile["turns"][0]["prompt"], "prompt 2")


if __name__ == "__main__":
    unittest.main()
