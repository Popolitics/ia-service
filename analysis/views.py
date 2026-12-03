from functools import lru_cache
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import AllowAny
from rest_framework.response import Response


@api_view(["GET"])
@permission_classes([AllowAny])
def health(request):
    return Response({"status": "ok"})

@lru_cache(maxsize=1)
def get_agent():
    from rag_an.agent import RagAgent
    from rag_an.config import get_settings
    from rag_an.models import configure
    s = get_settings()
    configure(s)
    return RagAgent(s)

@api_view(["POST"])
@permission_classes([AllowAny])
def chat(request):
    from rag_an.engine import format_sources
    question = (request.data.get("question") or "").strip()
    if not question:
        return Response({"error": "Question vide."}, status=400)
    answer, nodes = get_agent().ask(question, history=[])
    
    return Response({
        "answer": answer,
        "sources": format_sources(nodes),
    }) 