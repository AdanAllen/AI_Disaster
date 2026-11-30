import unittest

from app import app
from testing_utils import set_test_resident_state


class UIFeedbackTests(unittest.TestCase):
    def setUp(self):
        app.config.update(TESTING=True)
        self.client = app.test_client()

    def test_home_renders_honest_structured_summary_loading_state(self):
        html = self.client.get("/").get_data(as_text=True)

        self.assertIn('id="sr-summary-loading"', html)
        self.assertIn("Finding address…", html)
        self.assertIn("Preparing available official map checks…", html)
        self.assertIn("Waiting for mapped-source responses…", html)
        self.assertIn("Keeping unavailable checks separate…", html)
        self.assertIn("Checking eligible local-plan context…", html)
        self.assertIn(
            "show findings only after the available source checks return",
            html,
        )

    def test_home_does_not_steal_initial_keyboard_focus(self):
        html = self.client.get("/").get_data(as_text=True)

        self.assertIn('class="skip-link"', html)
        self.assertNotIn("autofocus", html)
        before_example_control = html.split("exampleAddressButton.addEventListener", 1)[0]
        self.assertNotIn("addressInput.focus()", before_example_control)
        self.assertLess(html.index('class="skip-link"'), html.index('id="address"'))

    def test_summary_has_scan_first_sections_and_plain_language_help(self):
        set_test_resident_state(self.client, {
            "zip_code": "94704",
            "lat": 37.8696,
            "lon": -122.2727,
            "address": "Berkeley City Hall, Berkeley, CA 94704",
            "city": "Berkeley",
            "county": "Alameda County",
            "location_mode": "address",
        })
        html = self.client.get("/risk_summary").get_data(as_text=True)

        self.assertIn("Your main hazard picture", html)
        self.assertIn("What deserves your attention", html)
        self.assertIn("Official source details and all returned checks", html)
        self.assertIn("What StayReady cannot determine", html)
        self.assertIn("Take one practical step now", html)
        self.assertIn("Update your progress", html)
        self.assertIn("FEMA flood zone X", html)
        self.assertIn("CGS Liquefaction Zones", html)
        self.assertIn("No mapped match found", html)
        self.assertIn("Not checked", html)

    def test_empty_summary_does_not_imply_checks_have_run(self):
        html = self.client.get("/risk_summary").get_data(as_text=True)
        self.assertIn(
            "Check an address to see local hazard evidence",
            html,
        )

    def test_map_defers_flood_and_reuses_loaded_layers(self):
        set_test_resident_state(self.client, {
            "zip_code": "94619",
            "location_mode": "zip",
        })
        html = self.client.get("/map").get_data(as_text=True)
        init_map = html.split("function initMap()", 1)[1].split(
            "// Load ZIP code boundary",
            1,
        )[0]

        self.assertNotIn("loadFloodZones()", init_map)
        self.assertIn("layers[layerType].addTo(map);", html)
        self.assertNotIn("layers[layerType] = null;", html)
        self.assertIn("if (state !== 'hidden')", html)
        self.assertIn("no data shown for this address or map area", html)
        self.assertIn("Other map layers are still available", html)
        self.assertIn("layerRequestState[layerType] === 'loaded'", html)

    def test_map_styles_zone_x_as_context_instead_of_zip_sized_fill(self):
        set_test_resident_state(self.client, {
            "zip_code": "94605",
            "location_mode": "zip",
        })
        html = self.client.get("/map").get_data(as_text=True)

        self.assertIn("const isContextZone = category.startsWith('Zone X');", html)
        self.assertIn("fillOpacity: isContextZone ? 0.08 : 0.58", html)
        self.assertIn("weight: isContextZone ? 1 : 2", html)

    def test_summary_address_checks_mark_corresponding_map_layers_relevant(self):
        set_test_resident_state(self.client, {
            "zip_code": "94704",
            "lat": 37.8696,
            "lon": -122.2727,
            "address": "Berkeley City Hall, Berkeley, CA 94704",
            "city": "Berkeley",
            "county": "Alameda County",
            "location_mode": "address",
        })
        self.client.get("/risk_summary")
        html = self.client.get("/map?hazard=flood").get_data(as_text=True)
        self.assertIn('layer-toggle flood is-summary-relevant', html)
        self.assertIn('const requestedHazard = "flood";', html)
        self.assertIn("requestedLayerMap[requestedHazard]", html)


if __name__ == "__main__":
    unittest.main()
