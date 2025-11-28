import gradio as gr
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA, LLMChain
from langchain.text_splitter import CharacterTextSplitter
from langchain_core.documents import Document
import chromadb
from datetime import datetime

# Load environment
load_dotenv()
os.environ["GOOGLE_API_KEY"] = "AIzaSyDnIERqObCqx0nG9jGquUvskoN5A2Xs98A"

# Initialize Gemini + Embeddings
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.7)
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

# ChromaDB setup (persistent)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
db_path = "./social_media_memory"

class SocialMediaAgent:
    def __init__(self):
        self.vectorstore = None
        self.idea_chain = self._setup_idea_chain()
        self.caption_chain = self._setup_caption_chain()
    
    def _setup_idea_chain(self):
        template = """
        Generate 5 creative social media post ideas for {platform} about {topic}.
        Style: {tone}. Make them engaging and specific.
        Format: Numbered list 1-5, one sentence each.
        """
        prompt = PromptTemplate(input_variables=["topic", "platform", "tone"], template=template)
        return LLMChain(llm=llm, prompt=prompt)
    
    def _setup_caption_chain(self):
        template = """
        Write a {platform} caption for this idea: {idea}
        Style: {tone}, max 280 characters, include 3 relevant hashtags.
        Make it engaging and call-to-action focused.
        """
        prompt = PromptTemplate(input_variables=["idea", "platform", "tone"], template=template)
        return LLMChain(llm=llm, prompt=prompt)
    
    def init_db(self):
        """Initialize or load ChromaDB"""
        try:
            self.vectorstore = Chroma(
                persist_directory=db_path,
                embedding_function=embeddings
            )
            print("Loaded existing memory!")
        except:
            self.vectorstore = Chroma.from_texts(
                texts=["Initial post"],
                embedding=embeddings,
                persist_directory=db_path
            )
            print("Created new memory!")
    
    def generate_content(self, topic, platform, tone):
        """Main agent function"""
        if self.vectorstore is None:
            self.init_db()
        
        # 1. Generate 5 ideas
        ideas_result = self.idea_chain.invoke({
            "topic": topic,
            "platform": platform,
            "tone": tone
        })
        ideas = ideas_result["text"].strip().split('\n')[:5]
        
        # 2. Generate captions for first 3 ideas
        captions = []
        for i, idea in enumerate(ideas[:3]):
            caption_result = self.caption_chain.invoke({
                "idea": idea.strip(),
                "platform": platform,
                "tone": tone
            })
            captions.append(caption_result["text"].strip())
        
        # 3. Search similar past content
        similar_docs = self.vectorstore.similarity_search(topic, k=2)
        similar_posts = [doc.page_content for doc in similar_docs]
        
        # 4. Save to memory
        for i, caption in enumerate(captions):
            doc = Document(
                page_content=f"{platform} - {tone}: {caption}",
                metadata={"topic": topic, "date": datetime.now().isoformat()}
            )
            self.vectorstore.add_documents([doc])
        self.vectorstore.persist()
        
        # 5. Generate schedule
        schedule = self._generate_schedule(platform)
        
        return ideas, captions, similar_posts, schedule
    
    def search_memory(self, query):
        """Search past generated posts"""
        if self.vectorstore is None:
            return ["No posts in memory yet!"]
        results = self.vectorstore.similarity_search(query, k=3)
        return [doc.page_content for doc in results]
    
    def _generate_schedule(self, platform):
        schedules = {
            "Twitter": "Mon 10AM, Wed 2PM, Fri 11AM",
            "Instagram": "Tue 9AM, Thu 6PM, Sat 1PM", 
            "LinkedIn": "Mon 8AM, Wed 9AM, Fri 10AM"
        }
        return schedules.get(platform, "Daily optimal times")

# Initialize agent
agent = SocialMediaAgent()

# Gradio UI
with gr.Blocks(title="🤖 Social Media Agent", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🚀 Social Media Content Agent\nPowered by Gemini + LangChain + ChromaDB")
    
    with gr.Tab("Generate Content"):
        with gr.Row():
            topic = gr.Textbox(label="Topic/Brand", placeholder="AI hiring tools")
            platform = gr.Dropdown(["Twitter", "Instagram", "LinkedIn"], label="Platform")
            tone = gr.Dropdown(["professional", "casual", "funny", "inspirational"], label="Tone")
        
        generate_btn = gr.Button("🎯 Generate Posts", variant="primary", size="lg")
        
        with gr.Row():
            with gr.Column():
                ideas_out = gr.Textbox(label="📋 5 Post Ideas", lines=8)
                captions_out = gr.Textbox(label="✍️ Captions + Hashtags", lines=8)
            with gr.Column():
                schedule_out = gr.Textbox(label="📅 Posting Schedule", lines=4)
                similar_out = gr.Textbox(label="💾 Similar Past Posts", lines=8)
        
        generate_btn.click(
            agent.generate_content,
            inputs=[topic, platform, tone],
            outputs=[ideas_out, captions_out, schedule_out, similar_out]
        )
    
    with gr.Tab("Search Memory"):
        search_query = gr.Textbox(label="Search past posts", placeholder="hiring content")
        search_btn = gr.Button("🔍 Search")
        search_results = gr.Textbox(label="Similar posts found", lines=10)
        
        search_btn.click(
            agent.search_memory,
            inputs=[search_query],
            outputs=[search_results]
        )

if __name__ == "__main__":
    demo.launch()
