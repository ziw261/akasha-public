from akasha import mcp_server


def test_mcp_memory_search_reports_validation_errors():
    response = mcp_server.memory_search({"limit": 1})

    assert response["error"] == "validation_error"


def test_mcp_graph_relationship_reports_validation_errors():
    response = mcp_server.memory_graph_create_relationship(
        {
            "context": {
                "caller_agent": "hermes",
                "persona": "nanami",
                "platform": "discord",
                "surface_context": "family_channel",
                "purpose": "chat",
            },
            "subject_entity_id": "00000000-0000-0000-0000-000000000000",
            "predicate": "related_to",
        }
    )

    assert response["error"] == "validation_error"
