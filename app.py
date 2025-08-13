#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Custom Prompt Library - Main Application

A comprehensive, semantic search-enabled library for managing AI prompts.
Optimized and simplified version with modular architecture.
"""

import os
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from database_unified import create_tables
from api_routes import router as api_router
from web_routes import router as web_router

# Initialize FastAPI app
app = FastAPI(
    title="Custom Prompt Library",
    description="A semantic search-enabled library for managing AI prompts",
    version="2.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize database
try:
    create_tables()
    print("Database initialized")
except Exception as e:
    print(f"Database initialization failed: {e}")

# Create required directories
os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# Static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")

# Include routers
app.include_router(api_router)
app.include_router(web_router)

def main():
    """Run the application."""
    print("Starting Custom Prompt Library v2.0...")
    print("Server will be available at: http://127.0.0.1:8000")
    print("Press Ctrl+C to stop the server\n")
    
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")

if __name__ == "__main__":
    main()
