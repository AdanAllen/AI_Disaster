import os
from concurrent.futures import ThreadPoolExecutor
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import app as stayready
from state_store import create_ephemeral_store, shared_state_is_required, store_backend_name, store_is_ready
from testing_utils import set_test_resident_state


BASE_DIR = Path(__file__).resolve().parents[1]


class SharedStateDeploymentTests(unittest.TestCase):
    def test_local_development_can_use_filesystem_state(self):
        with patch.dict(
            os.environ,
            {"DEPLOYMENT_ENV": "development", "REDIS_URL": ""},
            clear=True,
        ):
            store = create_ephemeral_store(default_timeout=60)

        self.assertEqual(store_backend_name(store), "filesystem")

    def test_production_and_staging_require_redis(self):
        for deployment_env in ("production", "staging"):
            with self.subTest(deployment_env=deployment_env):
                with patch.dict(
                    os.environ,
                    {"DEPLOYMENT_ENV": deployment_env, "REDIS_URL": ""},
                    clear=True,
                ):
                    self.assertTrue(shared_state_is_required())
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "REDIS_URL must be configured",
                    ):
                        create_ephemeral_store(default_timeout=60)

    def test_render_runtime_requires_redis_even_if_environment_is_mislabeled(self):
        with patch.dict(
            os.environ,
            {"DEPLOYMENT_ENV": "development", "REDIS_URL": "", "RENDER": "true"},
            clear=True,
        ):
            self.assertTrue(shared_state_is_required())
            with self.assertRaisesRegex(RuntimeError, "REDIS_URL must be configured"):
                create_ephemeral_store(default_timeout=60)

    def test_legacy_staging_environment_still_requires_shared_state(self):
        with patch.dict(
            os.environ,
            {"FLASK_ENV": "staging", "REDIS_URL": ""},
            clear=True,
        ):
            self.assertTrue(shared_state_is_required())
            with self.assertRaisesRegex(RuntimeError, "REDIS_URL must be configured"):
                create_ephemeral_store(default_timeout=60)

    def test_deployed_runtime_rejects_unreachable_redis(self):
        redis_client = Mock()
        redis_client.ping.side_effect = ConnectionError("unreachable")
        with patch.dict(
            os.environ,
            {"DEPLOYMENT_ENV": "production", "REDIS_URL": "redis://state.invalid"},
            clear=True,
        ), patch("redis.Redis.from_url", return_value=redis_client):
            with self.assertRaisesRegex(RuntimeError, "shared state could not start"):
                create_ephemeral_store(default_timeout=60)

    def test_render_blueprints_validate_and_use_readiness_health_checks(self):
        for filename in ("render.yaml", "render.staging.yaml"):
            with self.subTest(filename=filename):
                blueprint = (BASE_DIR / filename).read_text(encoding="utf-8")
                self.assertIn("python scripts/validate_release.py", blueprint)
                self.assertIn("healthCheckPath: /api/ready", blueprint)
                self.assertNotIn("healthCheckPath: /api/health", blueprint)

    def test_ci_startup_contract_probes_readiness(self):
        workflow = (BASE_DIR / ".github" / "workflows" / "ci.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("127.0.0.1:8099/api/ready", workflow)
        self.assertNotIn("127.0.0.1:8099/api/health", workflow)

    def test_readiness_fails_closed_when_deployed_state_is_not_shared(self):
        with patch.dict(
            os.environ,
            {"DEPLOYMENT_ENV": "staging", "REDIS_URL": ""},
            clear=True,
        ):
            response = stayready.app.test_client().get("/api/ready")

        self.assertEqual(response.status_code, 503)
        self.assertFalse(response.get_json()["checks"]["shared_state"])

    def test_readiness_fails_when_required_display_manifest_is_missing(self):
        with patch.object(stayready, "REQUIRED_LOCAL_ARTIFACTS", ("missing-file.geojson",)):
            response = stayready.app.test_client().get("/api/ready")
        self.assertEqual(response.status_code, 503)
        self.assertFalse(response.get_json()["checks"]["required_local_artifacts"])

    def test_concurrent_readiness_probes_use_independent_keys(self):
        from threading import Barrier

        barrier = Barrier(2, timeout=3)
        values = {}

        def set_value(key, value, timeout):
            values[key] = value
            barrier.wait()
            return True

        store = Mock(set=set_value, get=values.get, delete=values.pop)
        with ThreadPoolExecutor(max_workers=2) as executor:
            self.assertEqual(list(executor.map(store_is_ready, (store, store))), [True, True])
        self.assertFalse(values)


class PersonalizedResponsePrivacyTests(unittest.TestCase):
    def setUp(self):
        stayready.app.config.update(TESTING=True)
        self.client = stayready.app.test_client()

    def assert_private_response(self, response):
        self.assertEqual(
            response.headers.get("Cache-Control"),
            "private, no-store, max-age=0",
        )
        self.assertEqual(response.headers.get("Pragma"), "no-cache")
        self.assertEqual(response.headers.get("Expires"), "0")
        self.assertEqual(
            response.headers.get("X-Robots-Tag"),
            "noindex, nofollow, noarchive",
        )
        html = response.get_data(as_text=True)
        self.assertIn(
            '<meta name="robots" content="noindex, nofollow, noarchive"',
            html,
        )
        self.assertNotIn('<link rel="canonical"', html)

    def test_risk_summary_is_private_even_without_saved_location(self):
        response = self.client.get("/risk_summary")

        self.assertEqual(response.status_code, 200)
        self.assert_private_response(response)

    def test_map_is_private_when_it_contains_saved_location(self):
        set_test_resident_state(self.client, {
            "zip_code": "94601",
            "address": "1 Frank H Ogawa Plaza, Oakland, CA 94612",
            "location_mode": "address",
            "lat": 37.8054,
            "lon": -122.2728,
        })

        response = self.client.get("/map")

        self.assertEqual(response.status_code, 200)
        self.assert_private_response(response)

    def test_unpersonalized_map_remains_public_and_canonical(self):
        response = self.client.get("/map")
        html = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        self.assertNotIn("X-Robots-Tag", response.headers)
        self.assertNotEqual(
            response.headers.get("Cache-Control"),
            "private, no-store, max-age=0",
        )
        self.assertIn('<meta name="robots" content="index, follow"', html)
        self.assertIn(
            '<link rel="canonical" href="https://stayreadynow.org/map"',
            html,
        )

    def test_staging_disallows_crawlers_in_headers_metadata_and_robots(self):
        with patch.object(stayready, "PUBLIC_INDEXING_ENABLED", False):
            homepage = self.client.get("/")
            robots = self.client.get("/robots.txt")

        self.assertEqual(
            homepage.headers.get("X-Robots-Tag"),
            "noindex, nofollow, noarchive",
        )
        homepage_html = homepage.get_data(as_text=True)
        self.assertIn(
            '<meta name="robots" content="noindex, nofollow, noarchive"',
            homepage_html,
        )
        self.assertNotIn('<link rel="canonical"', homepage_html)
        self.assertEqual(robots.status_code, 200)
        self.assertEqual(robots.get_data(as_text=True), "User-agent: *\nDisallow: /\n")

    def test_static_asset_cache_policy_distinguishes_versioned_urls(self):
        versioned = self.client.get("/static/css/stayready.css?v=2026.08.29")
        unversioned = self.client.get("/static/css/stayready.css")

        self.assertEqual(versioned.status_code, 200)
        self.assertEqual(
            versioned.headers.get("Cache-Control"),
            "public, max-age=31536000, immutable",
        )
        self.assertEqual(unversioned.status_code, 200)
        self.assertEqual(
            unversioned.headers.get("Cache-Control"),
            "public, max-age=3600",
        )


if __name__ == "__main__":
    unittest.main()
