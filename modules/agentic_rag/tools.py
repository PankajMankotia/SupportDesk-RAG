# -*- coding: utf-8 -*-
"""
Agent Tools for RAG-based Support Assistant
============================================

This module defines tools that the agent can use:
1. RAG Retrieval - Search similar support tickets
2. Ticket Lookup - Get specific ticket by ID
3. Category Search - Filter tickets by category
4. Ticket Statistics - Get insights about ticket database
"""

import json
import os
from typing import List, Dict, Any
from langchain_core.tools import Tool
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document


class SupportTicketTools:
    """Collection of tools for the support assistant agent."""
    
    def __init__(self, tickets_path: str = '../../data/synthetic_tickets.json'):
        """
        Initialize ticket data + retrieval infrastructure once at startup.

        This keeps tool calls fast because embeddings/vector index are prepared
        ahead of time rather than rebuilt per request.
        """
        # Load tickets
        with open(tickets_path, 'r', encoding='utf-8') as f:
            self.tickets = json.load(f)
        
        # Create vector store for RAG
        self.embeddings = OpenAIEmbeddings(
            model=os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small')
        )
        self._setup_vectorstore()
    
    def _setup_vectorstore(self):
        """
        Build a semantic-search index from ticket text.

        Each ticket becomes one Document with metadata so agent responses can
        include both narrative context and structured filters/citations.
        """
        documents = []
        for ticket in self.tickets:
            content = f"""Ticket ID: {ticket['ticket_id']}
Title: {ticket['title']}
Description: {ticket['description']}
Resolution: {ticket['resolution']}
Category: {ticket['category']}
Priority: {ticket['priority']}"""
            
            doc = Document(
                page_content=content,
                metadata={
                    'ticket_id': ticket['ticket_id'],
                    'category': ticket['category'],
                    'priority': ticket['priority'],
                    'title': ticket['title']
                }
            )
            documents.append(doc)
        
        # Persist locally so repeated runs reuse indexed data on disk.
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory="./agent_vectorstore"
        )
    
    def search_similar_tickets(self, query: str) -> str:
        """
        Search for similar support tickets using semantic similarity.

        Args:
            query: User's problem description or question

        Returns:
            Formatted string with relevant tickets
        """
        if not query or not query.strip():
            return "Error: Please provide a search query."

        # If the query explicitly asks for critical issues, apply a priority
        # filter on top of semantic search rather than adding a separate tool.
        if "critical" in query.lower():
            results = self.vectorstore.similarity_search(query, k=3, filter={"priority": "Critical"})
        else:
            results = self.vectorstore.similarity_search(query, k=3)

        if not results:
            return "No similar tickets found."
        
        output = "Found similar tickets:\n\n"
        for i, doc in enumerate(results, 1):
            output += f"--- Ticket {i} ---\n"
            output += doc.page_content + "\n\n"
        
        return output
    
    def get_ticket_by_id(self, ticket_id: str) -> str:
        """
        Retrieve a specific ticket by its ID.
        
        Args:
            ticket_id: The ticket ID (e.g., TICK-001)
            
        Returns:
            Formatted ticket details or error message
        """
        if not ticket_id or not ticket_id.strip():
            return "Error: Please provide a ticket ID (e.g., TICK-001)"

        # Normalize input to avoid case/whitespace mismatches.
        ticket_id = ticket_id.upper().strip()

        if not ticket_id.startswith("TICK-"):
            return f"Error: Invalid format. Ticket IDs look like TICK-001, TICK-002, etc. You provided: '{ticket_id}'"

        for ticket in self.tickets:
            if ticket['ticket_id'] == ticket_id:
                return f"""Ticket ID: {ticket['ticket_id']}
Title: {ticket['title']}
Description: {ticket['description']}
Resolution: {ticket['resolution']}
Category: {ticket['category']}
Priority: {ticket['priority']}
Created: {ticket['created_date']}
Resolved: {ticket['resolved_date']}"""

        return f"Ticket '{ticket_id}' not found. Check the ID and try again."
    
    def search_by_category(self, category: str) -> str:
        """
        Find all tickets in a specific category.
        
        Args:
            category: Category name (e.g., Authentication, Database, Payment)
            
        Returns:
            List of tickets in the category
        """
        if not category or not category.strip():
            available = list(set(t['category'] for t in self.tickets))
            return f"Error: Please provide a category. Available: {', '.join(available)}"

        # Normalize category string for case-insensitive exact matching.
        category = category.strip()
        matching = [t for t in self.tickets if t['category'].lower() == category.lower()]

        if not matching:
            available = list(set(t['category'] for t in self.tickets))
            return f"No tickets found in category '{category}'. Available categories: {', '.join(available)}"
        
        output = f"Found {len(matching)} tickets in category '{category}':\n\n"
        for ticket in matching:
            output += f"• [{ticket['ticket_id']}] {ticket['title']} (Priority: {ticket['priority']})\n"
        
        return output
    
    def get_ticket_statistics(self, input: str = "") -> str:
        """
        Get statistics and insights about the ticket database.
        
        Args:
            input: Optional parameter (not used, but required by Tool interface)
            
        Returns:
            Statistics about tickets
        """
        total = len(self.tickets)
        
        # Aggregate counts for dashboard/overview style questions.
        # Using dict accumulation keeps this dependency-free and explicit.
        categories = {}
        priorities = {}
        for ticket in self.tickets:
            categories[ticket['category']] = categories.get(ticket['category'], 0) + 1
            priorities[ticket['priority']] = priorities.get(ticket['priority'], 0) + 1
        
        output = f"Ticket Database Statistics:\n"
        output += f"Total Tickets: {total}\n\n"
        
        output += "By Category:\n"
        for cat, count in sorted(categories.items(), key=lambda x: x[1], reverse=True):
            output += f"  • {cat}: {count}\n"
        
        output += "\nBy Priority:\n"
        for pri, count in sorted(priorities.items(), key=lambda x: x[1], reverse=True):
            output += f"  • {pri}: {count}\n"
        
        return output
    
    def get_tools(self) -> List[Tool]:
        """
        Get all tools as LangChain Tool objects.
        
        Returns:
            List of Tool objects for the agent
        """
        # Tool descriptions are part of the model prompt context.
        # High-quality descriptions materially improve tool-selection accuracy.
        return [
            Tool(
                name="SearchSimilarTickets",
                func=self.search_similar_tickets,
                description="""Search for similar support tickets using semantic similarity.
Use this for troubleshooting questions like "how to fix X", "why is X happening",
"users experiencing X", or finding similar past issues.
Input: a clear description of the problem or question.
This is the PRIMARY tool for "how to fix" questions."""
            ),
            Tool(
                name="GetTicketByID",
                func=self.get_ticket_by_id,
                description="""Retrieve details of a specific ticket by its exact ID.
Use when the user mentions a specific ticket number like TICK-001, TICK-005, etc.
Input: a ticket ID (e.g., 'TICK-001').
Do NOT use this for searching -- only for getting known ticket details."""
            ),
            Tool(
                name="SearchByCategory",
                func=self.search_by_category,
                description="""Find ALL tickets in a specific category.
Use when the user asks "what X issues have we seen" or "show me all X tickets".
Categories include: Authentication, Database, Payment, Performance, Email, Mobile.
Input: a category name (e.g., 'Database', 'Authentication')."""
            ),
            Tool(
                name="GetTicketStatistics",
                func=self.get_ticket_statistics,
                description="""Get statistics and overview of the ticket database.
Use when the user asks "how many tickets", "give me an overview", or "statistics".
No input needed -- provides total count, category breakdown, and priority breakdown."""
            )
        ]
