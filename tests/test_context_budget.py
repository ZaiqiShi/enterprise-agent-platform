import unittest

from agent_platform.memory.budget import (
    ContextBudgetError,
    estimate_message,
    estimate_messages,
)

from agent_platform.memory.conversation import (
    ConversationMemory,
)


class TestContextBudget(unittest.TestCase):

    def test_utf8_estimation(self):
        english = {
            "role": "user",
            "content": "abc",
        }

        chinese = {
            "role": "user",
            "content": "你好啊",
        }

        self.assertGreater(
            estimate_message(chinese),
            estimate_message(english),
        )

    def test_budget_boundary(self):
        required = [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "Q"},
        ]

        budget = estimate_messages(required)

        memory = ConversationMemory(
            system_prompt="S",
            max_input_units=budget,
        )

        self.assertEqual(
            memory.build_messages("Q"),
            required,
        )

    def test_trim_old_history(self):
        memory = ConversationMemory(
            system_prompt="S",
            max_turns=5,
            max_input_units=100,
        )

        memory.add_turn("A" * 100, "B" * 100)
        memory.add_turn("Q2", "A2")

        messages = memory.build_messages("Q3")

        self.assertEqual(
            [m["content"] for m in messages],
            ["S", "Q2", "A2", "Q3"],
        )

        self.assertLessEqual(
            estimate_messages(messages),
            100,
        )

        self.assertEqual(len(memory), 2)

    def test_preserve_continuous_history(self):
        memory = ConversationMemory(
            system_prompt="S",
            max_input_units=100,
        )

        memory.add_turn("Q1", "A1")
        memory.add_turn("X" * 200, "Y" * 200)
        memory.add_turn("Q3", "A3")

        messages = memory.build_messages("Q4")

        self.assertEqual(
            [m["content"] for m in messages],
            ["S", "Q3", "A3", "Q4"],
        )

    def test_required_messages_exceed_budget(self):
        memory = ConversationMemory(
            system_prompt="S",
            max_input_units=100,
        )

        with self.assertRaises(ContextBudgetError):
            memory.build_messages("X" * 200)

        self.assertEqual(len(memory), 0)

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            ConversationMemory(
                system_prompt="S",
                max_input_units=0,
            )


if __name__ == "__main__":
    unittest.main()
