"""
Production deployment guide for Name Anagram Generator Web
"""

import os

# Server Configuration
class DevelopmentConfig:
    """Development server configuration"""
    DEBUG = True
    TESTING = False
    PORT = 5000
    HOST = "127.0.0.1"
    THREADED = True


class ProductionConfig:
    """Production server configuration"""
    DEBUG = False
    TESTING = False
    PORT = int(os.getenv("PORT", 5000))
    HOST = "0.0.0.0"
    THREADED = True
    # Add security headers
    SESSION_COOKIE_SECURE = True
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"


class TestingConfig:
    """Testing configuration"""
    DEBUG = False
    TESTING = True
    PORT = 5001


# Select config based on environment
env = os.getenv("FLASK_ENV", "development")
if env == "production":
    config = ProductionConfig
elif env == "testing":
    config = TestingConfig
else:
    config = DevelopmentConfig


if __name__ == "__main__":
    print(f"Configuration: {config.__name__}")
    print(f"Debug: {config.DEBUG}")
    print(f"Port: {config.PORT}")
