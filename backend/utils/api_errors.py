"""Turning the errors of a backend call into HTTP errors, the same way for every API."""

from fastapi import HTTPException

from utils.mongo import MongoNotConfigured


def call_or_http_error(func, *args, **kwargs):
    """
    Run `func`; map what it raises to an HTTP error:
        KeyError → 404 (not found), ValueError → 400 (bad input),
        MongoDB login refused, unreachable or not configured → 503.
    """
    from pymongo.errors import OperationFailure, PyMongoError

    try:
        return func(*args, **kwargs)
    except KeyError as exc:
        raise HTTPException(404, str(exc.args[0]) if exc.args else "Not found.") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except OperationFailure as exc:  # usually a wrong username or password
        raise HTTPException(503, f"MongoDB refused the request: {exc}") from exc
    except (MongoNotConfigured, PyMongoError) as exc:
        raise HTTPException(503, f"MongoDB unavailable: {exc}") from exc
