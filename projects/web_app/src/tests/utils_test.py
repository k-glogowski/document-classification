def assert_positive_response(response, from_cache: bool = False):
    assert response.status_code == 200
    assert response.headers.get("content-type") == "application/json"
    assert response.headers.get("X-Readed-From-Cache") == str(from_cache).lower()
    response_json = response.json()
    assert "cluster" in response_json
    assert response_json["cluster"] is not None
    assert isinstance(response_json["cluster"], int)