from app.services import auth_service as auth_module
from app.services.auth_service import AuthService


def test_user_database_client_uses_the_public_key_and_request_jwt(monkeypatch) -> None:
    calls: list[tuple[str, str]] = []

    class PostgrestStub:
        token = None

        def auth(self, token: str) -> None:
            self.token = token

    class ClientStub:
        def __init__(self) -> None:
            self.postgrest = PostgrestStub()

    client_stub = ClientStub()

    def fake_create_client(url: str, key: str) -> ClientStub:
        calls.append((url, key))
        return client_stub

    monkeypatch.setattr(auth_module, "create_client", fake_create_client)
    monkeypatch.setattr(auth_module.settings, "SUPABASE_URL", "https://project.example")
    monkeypatch.setattr(auth_module.settings, "SUPABASE_ANON_KEY", "public-anon-key")

    client = AuthService().user_client("user-access-token")

    assert client is client_stub
    assert calls == [
        ("https://project.example", "public-anon-key"),
        ("https://project.example", "public-anon-key"),
    ]
    assert client_stub.postgrest.token == "user-access-token"
