import requests
from src.config import API_KEY, BASE_URL


class APIClient:

    def __init__(self):
        self.base_url = BASE_URL
        self.headers = {
            "X-API-Key": API_KEY
        }

    def get(self, endpoint, params=None):
        response = requests.get(
            f"{self.base_url}/{endpoint.lstrip('/')}",
            headers=self.headers,
            params=params,
            timeout=30,
            allow_redirects=False
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"API error: {response.status_code}"
            )
        return response.json()

    def get_health(self):
        return self.get("health")

    def get_events(self):
        return self.get("events")

    def get_archive(self):
        return self.get("archive")

    def get_archive_file(self, event_type, quarter):
        return self.get(
            f"archive/{event_type}/{quarter}"
        )