from django.urls import path
from analysis.views import chat, health

urlpatterns = [
    path("health/", health, name="health"),
    path("chat/", chat, name="chat"),
]
