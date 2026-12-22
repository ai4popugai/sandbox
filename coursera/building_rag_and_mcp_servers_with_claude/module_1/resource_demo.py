from mcp.server import MCPServer

mcp = MCPServer("resource-demo")

@mcp.resource("docs://list")
def list_docs():
    return [
        {"id":1, "title":"1" },
        {"id":2, "title":"2" },
        {"id":3, "title":"3" },
    ]

@mcp.resource("docs://{doc_id}")
def get_doc(doc_id):
    return {
        "id":doc_id,
        "content":{"title":f"This is a content for document {doc_id}"},
    }

@mcp.resource("mcp://inspector")
def inspector():
    return {
        "server": mcp.name,
        "resources": [
            "docs://list",
            "docs://{doc_id}",
            "mcp://inspector"
        ]
    }

if __name__ == "__main__":
    mcp.run(transport="stdio")
