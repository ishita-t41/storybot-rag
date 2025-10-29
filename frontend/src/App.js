import React, { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import './App.css';

function App() {
  const [messages, setMessages] = useState([]);
  const [inputMessage, setInputMessage] = useState('');
  const [isStoryMode, setIsStoryMode] = useState(false);
  const [isHistoryEnabled, setIsHistoryEnabled] = useState(true);
  const [isLoading, setIsLoading] = useState(false);
  const [isDropdownOpen, setIsDropdownOpen] = useState(false);
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const sendMessage = async () => {
    if (!inputMessage.trim()) return;

    const userMessage = {
      type: 'user',
      message: inputMessage,
      timestamp: new Date().toLocaleString()
    };

    setMessages(prev => [...prev, userMessage]);
    setIsLoading(true);

    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          message: inputMessage,
          mode: isStoryMode ? 'story' : 'general',
          use_history: isHistoryEnabled
        }),
      });

      const data = await response.json();

      const botMessage = {
        type: 'bot',
        message: data.bot_reply,
        timestamp: data.metadata.timestamp,
        metadata: data.metadata
      };

      setMessages(prev => [...prev, botMessage]);
    } catch (error) {
      const errorMessage = {
        type: 'bot',
        message: 'Sorry, there was an error processing your message.',
        timestamp: new Date().toLocaleString()
      };
      setMessages(prev => [...prev, errorMessage]);
    }

    setIsLoading(false);
    setInputMessage('');
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const resetChat = async () => {
    try {
      // Clear database history
      const response = await fetch('/api/chat/history', {
        method: 'DELETE',
        headers: {
          'Content-Type': 'application/json',
        },
      });

      if (response.ok) {
        const data = await response.json();
        console.log(`Reset successful: ${data.message}`);
      } else {
        console.error('Failed to reset chat history on server');
      }
    } catch (error) {
      console.error('Error resetting chat history:', error);
    }

    // Clear local frontend state regardless of API call result
    setMessages([]);
  };

  return (
    <div className="App">
      <div className="chat-container">
        <div className="chat-header">
          <h1>StoryBot Chat</h1>
          <div className="controls">
            <div className="mode-selector">
              <div className="dropdown">
                <button 
                  className="dropdown-btn"
                  onClick={() => setIsDropdownOpen(!isDropdownOpen)}
                >
                  {isStoryMode ? 'Story' : 'General'}
                  <span className={`dropdown-arrow ${isDropdownOpen ? 'open' : ''}`}>▼</span>
                </button>
                {isDropdownOpen && (
                  <div className="dropdown-menu">
                    <button 
                      className={`dropdown-item ${!isStoryMode ? 'active' : ''}`}
                      onClick={() => {
                        setIsStoryMode(false);
                        setIsHistoryEnabled(true);
                        setIsDropdownOpen(false);
                      }}
                    >
                      General
                    </button>
                    <button 
                      className={`dropdown-item ${isStoryMode ? 'active' : ''}`}
                      onClick={() => {
                        setIsStoryMode(true);
                        setIsHistoryEnabled(false);
                        setIsDropdownOpen(false);
                      }}
                    >
                      Story
                    </button>
                  </div>
                )}
              </div>
            </div>
            <div className="toggle-group">
              <label className="toggle-label">
                <span>History</span>
                <div className="toggle-switch">
                  <input
                    type="checkbox"
                    checked={isHistoryEnabled}
                    disabled={isStoryMode}
                    onChange={(e) => {
                      if (!isStoryMode) {
                        setIsHistoryEnabled(e.target.checked);
                      }
                    }}
                  />
                  <span className="slider"></span>
                </div>
              </label>
            </div>
            <button className="clear-btn" onClick={resetChat}>
              Reset
            </button>
          </div>
        </div>

        <div className="chat-messages">
          {messages.map((msg, index) => (
            <div key={index} className={`message ${msg.type}`}>
              <div className="message-content">
                <div className="message-text">
                  {msg.type === 'bot' ? (
                    <ReactMarkdown>{msg.message}</ReactMarkdown>
                  ) : (
                    msg.message
                  )}
                </div>
                <div className="message-timestamp">{msg.timestamp}</div>
              </div>
            </div>
          ))}
          {isLoading && (
            <div className="message bot">
              <div className="message-content">
                <div className="message-text typing">
                  <span></span>
                  <span></span>
                  <span></span>
                </div>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <div className="chat-input">
          <div className="input-container">
            <textarea
              value={inputMessage}
              onChange={(e) => setInputMessage(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Type your message here..."
              rows={1}
              disabled={isLoading}
            />
            <button 
              onClick={sendMessage} 
              disabled={isLoading || !inputMessage.trim()}
              className="send-btn"
            >
              Send
            </button>
          </div>
          <div className="mode-indicator">
            Mode: {isStoryMode ? 'Story' : 'General'} | 
            History: {isHistoryEnabled ? 'On' : 'Off'}
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;
