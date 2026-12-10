import unittest

from agent_platform.memory.conversation import (
    ConversationMemory,
)


class TestConversationMemory(unittest.TestCase):

    def setUp(self):
        self.memory = ConversationMemory(
            system_prompt="You are an assistant.",
            max_turns=2,
        )

    def test_empty_history(self):
        messages = self.memory.build_messages("Hello")

        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")

    def test_multi_turn(self):
        self.memory.add_turn("Question 1", "Answer 1")

        messages = self.memory.build_messages(
            "Question 2"
        )

        self.assertEqual(len(messages), 4)

        self.assertEqual(
            messages[1]["content"],
            "Question 1",
        )

        self.assertEqual(
            messages[2]["content"],
            "Answer 1",
        )

    def test_sliding_window(self):
        self.memory.add_turn("Q1", "A1")
        self.memory.add_turn("Q2", "A2")
        self.memory.add_turn("Q3", "A3")

        self.assertEqual(len(self.memory), 2)

        messages = self.memory.build_messages("Q4")

        self.assertEqual(
            [message["content"] for message in messages],
            ["You are an assistant.", "Q2", "A2",
             "Q3", "A3", "Q4"],
        )

    def test_clear(self):
        self.memory.add_turn("Hello", "Hi")

        self.memory.clear()

        self.assertEqual(len(self.memory), 0)
        self.assertEqual(
            len(self.memory.build_messages("New")),
            2,
        )

    def test_build_does_not_change_history(self):
        self.memory.add_turn("Q1", "A1")

        messages = self.memory.build_messages("Q2")
        messages[1]["content"] = "Modified"

        new_messages = self.memory.build_messages("Q3")

        self.assertEqual(len(self.memory), 1)
        self.assertEqual(
            new_messages[1]["content"],
            "Q1",
        )

    def test_invalid_max_turns(self):
        with self.assertRaises(ValueError):
            ConversationMemory(
                system_prompt="test",
                max_turns=0,
            )


if __name__ == "__main__":
    unittest.main()
