from .main import app

if __name__ == "__main__":
    import uvicorn

    from .settings import settings

    uvicorn.run(app, host=settings.server.host, port=settings.server.port)
