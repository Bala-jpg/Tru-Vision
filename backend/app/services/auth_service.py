from typing import Any

from app.config import settings

try:
    from supabase import Client, create_client
except ImportError:
    create_client = None
    Client = Any


class AuthService:
    def __init__(self):
        self._client: Client | None = None
        if create_client and settings.SUPABASE_URL and settings.SUPABASE_ANON_KEY:
            try:
                self._client = create_client(settings.SUPABASE_URL, settings.SUPABASE_ANON_KEY)
            except Exception as e:
                print(f"Supabase client initialization failed: {e}")

    @property
    def client(self) -> Client | None:
        return self._client

    def user_client(self, access_token: str) -> Client | None:
        """Create a request-scoped anon client carrying the user's JWT for RLS."""
        if not create_client or not settings.SUPABASE_URL or not settings.SUPABASE_ANON_KEY:
            return None
        client = create_client(settings.SUPABASE_URL, settings.SUPABASE_ANON_KEY)
        client.postgrest.auth(access_token)
        return client

    def verify_token(self, token: str) -> dict | None:
        """
        Verifies a user token/JWT sent from the extension.
        Returns user info if valid, else None.
        """
        if not self.client:
            # Under mock environment, bypass validation for testing
            if settings.DEBUG:
                return {"id": "mock-user", "email": "mock@example.com"}
            return None

        try:
            user_response = self.client.auth.get_user(token)
            if user_response and user_response.user:
                return {"id": user_response.user.id, "email": user_response.user.email}
        except Exception as e:
            print(f"Token verification failed: {e}")
        return None
