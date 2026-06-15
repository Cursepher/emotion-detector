import { useState, useEffect } from 'react'
import ChatBox from './components/ChatBox'
import './App.css'

function App() {
  const [messages, setMessages] = useState([
    {
      id: 1,
      text: "Hi! Tell me what you're feeling and I'll analyze your emotion.",
      sender: 'bot'
    }
  ])
  const [loading, setLoading] = useState(false)

  const sendMessage = async (text) => {
    if (!text.trim()) return

    // Add user message
    const userMessage = {
      id: messages.length + 1,
      text: text,
      sender: 'user'
    }
    setMessages(prev => [...prev, userMessage])
    setLoading(true)

    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({ text: text })
      })

      if (!response.ok) {
        throw new Error('Failed to predict emotion')
      }

      const data = await response.json()

      // Add bot response with reasoning
      const botMessage = {
        id: messages.length + 2,
        text: data.reasoning,
        sender: 'bot'
      }
      setMessages(prev => [...prev, botMessage])
    } catch (error) {
      console.error('Error:', error)
      const errorMessage = {
        id: messages.length + 2,
        text: 'Sorry, I encountered an error predicting your emotion. Please try again.',
        sender: 'bot'
      }
      setMessages(prev => [...prev, errorMessage])
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app">
      <div className="container">
        <header className="header">
          <h1>Emotion Detector</h1>
          <p>Chat with me and I'll identify your emotions</p>
        </header>
        <ChatBox messages={messages} onSendMessage={sendMessage} loading={loading} />
      </div>
    </div>
  )
}

export default App
