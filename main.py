"""Entry point for the Marketing Agent Remote Control server."""

import uvicorn

import config

if __name__ == "__main__":
    uvicorn.run("server:app", host=config.HOST, port=config.PORT, reload=True)
