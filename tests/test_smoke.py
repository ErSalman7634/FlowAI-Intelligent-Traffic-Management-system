import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class FlowAIRuntimeSmokeTest(unittest.TestCase):
    def test_streamlit_app_executes_with_builtin_synthetic_data(self):
        app_path = Path(__file__).resolve().parents[1] / "app_fixed.py"
        app = AppTest.from_file(str(app_path), default_timeout=120).run()
        self.assertEqual(
            len(app.exception), 0,
            msg="Streamlit app raised exceptions: " + "; ".join(
                str(item.value) for item in app.exception
            ),
        )
        self.assertTrue(
            any("FlowAI" in str(item.value) for item in app.title),
            msg="Expected FlowAI page title was not rendered.",
        )


if __name__ == "__main__":
    unittest.main()
