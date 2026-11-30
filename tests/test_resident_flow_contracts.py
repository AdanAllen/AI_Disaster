import unittest
from pathlib import Path

from app import app


BASE_DIR = Path(__file__).resolve().parents[1]
TEMPLATES_DIR = BASE_DIR / "templates"


class ResidentFlowContractTests(unittest.TestCase):
    def setUp(self):
        app.config.update(TESTING=True)
        self.client = app.test_client()

    def test_address_autocomplete_uses_accessible_combobox_contract(self):
        html = self.client.get("/").get_data(as_text=True)
        home_script = (TEMPLATES_DIR / "home.html").read_text(encoding="utf-8")

        for expected in (
            'role="combobox"',
            'aria-autocomplete="list"',
            'aria-controls="address-suggestions"',
            'aria-expanded="false"',
            'role="listbox"',
            'id="address-suggestion-status"',
        ):
            self.assertIn(expected, html)

        for expected in (
            "aria-activedescendant",
            "aria-selected",
            "ArrowDown",
            "ArrowUp",
            "event.key === 'Enter'",
            "event.key === 'Escape'",
            "new AbortController()",
            "suggestionRequestSequence",
        ):
            self.assertIn(expected, home_script)

    def test_public_example_uses_normal_address_selection_path(self):
        html = self.client.get("/").get_data(as_text=True)
        home_script = (TEMPLATES_DIR / "home.html").read_text(encoding="utf-8")

        self.assertIn("Oakland City Hall’s public civic address", html)
        self.assertIn("1 Frank H Ogawa Plz, Oakland, CA 94612", home_script)
        self.assertIn("candidateInput.value = '';", home_script)
        self.assertIn("addressInput.dispatchEvent(new Event('input'", home_script)
        self.assertNotIn("exampleAddressButton.addEventListener('click', function() {\n            form.submit", home_script)

    def test_first_action_progress_is_local_private_and_resettable(self):
        summary = (TEMPLATES_DIR / "_risk_summary_reference.html").read_text(encoding="utf-8")
        script = (BASE_DIR / "static" / "js" / "risk-summary-actions.js").read_text(encoding="utf-8")

        for expected in (
            "data-first-action-planner",
            'value="done"',
            'value="already_done"',
            'value="not_now"',
            "Clear saved progress",
            "stored only in this browser using a generic action ID",
            "Your address and hazard findings are not stored with it",
            "data-print-action-plan",
        ):
            self.assertIn(expected, summary)

        self.assertIn("window.localStorage.setItem", script)
        self.assertIn("window.localStorage.removeItem", script)
        self.assertIn("window.trackStayReadyEvent('action_completed'", script)
        self.assertIn("action_id: actionId", script)
        self.assertIn("window.print()", script)
        self.assertNotIn("address", script.lower())
        self.assertNotIn("coordinates", script.lower())

    def test_analytics_distinguishes_submission_from_success(self):
        base = (TEMPLATES_DIR / "base.html").read_text(encoding="utf-8")
        home_script = (TEMPLATES_DIR / "home.html").read_text(encoding="utf-8")

        self.assertIn("'address_search_submitted'", base)
        self.assertIn("'risk_summary_loaded'", base)
        self.assertIn("trackStayReadyEvent('address_search_submitted'", home_script)
        self.assertNotIn("'address_search_completed'", base)

    def test_home_uses_right_sized_responsive_artwork(self):
        base = (TEMPLATES_DIR / "base.html").read_text(encoding="utf-8")
        home = (TEMPLATES_DIR / "_home_reference.html").read_text(encoding="utf-8")

        self.assertIn("logo-mark-96.png", base)
        self.assertNotIn("filename='logo-mark.png'", base)
        self.assertIn("stayready-civic-skyline-720.jpg", home)
        self.assertIn("stayready-civic-skyline-1200.jpg", home)
        self.assertIn('width="1200" height="539"', home)
        self.assertIn('fetchpriority="high"', home)
        self.assertLess((BASE_DIR / "static" / "logo-mark-96.png").stat().st_size, 50_000)
        self.assertLess((BASE_DIR / "static" / "stayready-civic-skyline-1200.jpg").stat().st_size, 150_000)


if __name__ == "__main__":
    unittest.main()
