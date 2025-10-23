#!/usr/bin/env python3
"""
Unified EQ Assessment API
Provides EQ evaluation and report generation services
"""

import json
import os
import re
import logging
import time
from typing import List, Dict, Any, Optional
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, validator
import dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

dotenv.load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Simple rate limiting storage (in production, use Redis or database)
rate_limit_storage = {}

# FastAPI App
app = FastAPI(
    title="EQ Assessment API", 
    description="Unified API for EQ evaluation and personalized report generation", 
    version="2.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple rate limiting function
def check_rate_limit(client_ip: str, endpoint: str, max_requests: int, window_seconds: int = 60):
    """Simple rate limiting check"""
    current_time = time.time()
    key = f"{client_ip}:{endpoint}"
    
    if key not in rate_limit_storage:
        rate_limit_storage[key] = []
    
    # Remove old requests outside the window
    rate_limit_storage[key] = [
        req_time for req_time in rate_limit_storage[key] 
        if current_time - req_time < window_seconds
    ]
    
    # Check if limit exceeded
    if len(rate_limit_storage[key]) >= max_requests:
        raise HTTPException(
            status_code=429, 
            detail=f"Rate limit exceeded. Max {max_requests} requests per {window_seconds} seconds."
        )
    
    # Add current request
    rate_limit_storage[key].append(current_time)

# API Models with validation

# Evaluation API Models
class DemographicsData(BaseModel):
    role: str = Field(..., min_length=1, max_length=100)
    experience_level: str = Field(..., min_length=1, max_length=50)
    industry: str = Field(..., min_length=1, max_length=100)
    
    @validator('role', 'experience_level', 'industry')
    def validate_non_empty(cls, v):
        if not v.strip():
            raise ValueError('Field cannot be empty')
        return v.strip()

class QuadrantData(BaseModel):
    quadrant_name: str = Field(..., min_length=1, max_length=100)
    components: List[str] = Field(..., min_items=1, max_items=10)
    question: str = Field(..., min_length=10, max_length=1000)
    answer: str = Field(..., min_length=1, max_length=2000)
    
    @validator('components')
    def validate_components(cls, v):
        if not all(component.strip() for component in v):
            raise ValueError('All components must be non-empty')
        return [component.strip() for component in v]

class UserAnswerRequest(BaseModel):
    demographics: DemographicsData
    quadrants: Dict[str, QuadrantData]

class EvaluationResponse(BaseModel):
    scores: Dict[str, Any]  # Dictionary with quadrant keys and their scores (numbers or "Not enough information")

# --- EQ REPORT GENERATION MODELS (updated for external API) ---
class QuestionAnswerData(BaseModel):
    """Individual question-answer pair with score"""
    question: str
    answer: str
    score: float

class ComponentData(BaseModel):
    """Component with name, score, and question data"""
    name: str
    score: float
    data: List[QuestionAnswerData]

class QuadrantReportData(BaseModel):
    """Quadrant data for external API"""
    quadrant_name: str
    overall_score: float
    components: List[ComponentData]

class ReportDemographics(BaseModel):
    """Demographics for report generation"""
    role: str
    experience_level: str
    industry: str

class AssessmentInput(BaseModel):
    """Input for external EQ report generation API"""
    demographics: ReportDemographics
    quadrants: Dict[str, QuadrantReportData]

class EQReportOutput(BaseModel):
    """The structured output containing all report sections."""
    ai_generated_eq_quadrant_1st_summary: str
    ai_generated_eq_quadrant_1st_details: str
    ai_generated_eq_quadrant_1st_summary_type2: str
    ai_generated_employer_recommendation_1stquadrant: str
    ai_generated_eq_quadrant_2nd_summary: str
    ai_generated_eq_quadrant_2nd_details: str
    ai_generated_eq_quadrant_2nd_summary_type2: str
    ai_generated_employer_recommendation_2ndquadrant: str
    ai_generated_eq_quadrant_3rd_summary: str
    ai_generated_eq_quadrant_3rd_details: str
    ai_generated_eq_quadrant_3rd_summary_type2: str
    ai_generated_employer_recommendation_3rdquadrant: str
    ai_generated_eq_quadrant_4th_summary: str
    ai_generated_eq_quadrant_4th_details: str
    ai_generated_eq_quadrant_4th_summary_type2: str
    ai_generated_employer_recommendation_4thquadrant: str
    ai_generated_development_recommendation: str

# --- EQ REPORT GENERATION PROMPT TEMPLATE ---
GEMINI_REPORT_PROMPT_TEMPLATE = """Bạn là một Chuyên gia Phân tích Đánh giá EQ, chuyên tạo ra các phân tích chuyên sâu, chính xác dựa trên các khuôn khổ đã được thiết lập từ các bài đánh giá trí tuệ cảm xúc. Phân tích của bạn phải tuân thủ nghiêm ngặt các khuôn khổ EQ hiện có mà không tạo ra bất kỳ khái niệm mới nào.

## CẤU TRÚC ĐẦU VÀO

Bạn sẽ nhận được:

- Điểm số các góc phần tư EQ (thang điểm 1-10)
- Điểm số các thành phần cho mỗi góc phần tư
- Câu trả lời của người dùng cho các câu hỏi đánh giá
- Các thẻ (tag) chỉ định các phần đầu ra bắt buộc

## YÊU CẦU ĐẦU RA

### Đối với <ai_generated_eq_quadrant_[1st/2nd/3rd/4th]_summary>

Tạo một bản tóm tắt ngắn gọn (TỐI ĐA 400 ký tự) bao gồm:

- Diễn giải điểm số so với thang 10 điểm
- Điểm mạnh/khu vực cần cải thiện chính
- Các chỉ báo hành vi cốt lõi từ khuôn khổ của góc phần tư

Định dạng: Ngôn ngữ tiếng Việt trực tiếp, có tính hành động, tập trung vào các hành vi có thể quan sát được.

### Đối với <ai_generated_eq_quadrant_[1st/2nd/3rd/4th]_details>

Tạo phân tích chi tiết theo ĐÚNG cấu trúc sau:

1.  **In đậm lập luận chính** (kết luận then chốt từ dữ liệu)
2.  Đoạn văn giải thích, liên kết với các yếu tố cụ thể trong khuôn khổ
3.  Lặp lại 3-4 lần cho các khía cạnh khác nhau

Tập trung vào các thành phần có điểm ≥7/10 là điểm mạnh. Tham chiếu đến các khuôn khổ cụ thể:

- Góc phần tư 1: Các phong cách lãnh đạo, mô hình tự đánh giá, giá trị cá nhân, nhận thức cảm xúc
- Góc phần tư 2: Các phương pháp kiểm soát cảm xúc (CBT/ACT), các yếu tố khả năng phục hồi, tư duy phát triển, sự đáng tin cậy, tinh thần sở hữu, động lực nội tại
- Góc phần tư 3: Tam giác thấu cảm, lắng nghe hiệu quả, nhận thức tổ chức
- Góc phần tư 4: Các yếu tố tin cậy, mô hình phản hồi, phong cách giải quyết xung đột, chiến thuật gây ảnh hưởng, lãnh đạo truyền cảm hứng, động lực nhóm

### Đối với <ai_generated_eq_quadrant_[1st/2nd/3rd/4th]_summary_type2>

Tóm tắt tập trung vào công việc, nhấn mạnh:

- Hàm ý về năng lực lãnh đạo
- Tác động đến hợp tác nhóm
- Hiệu quả chuyên môn
- Khuôn mẫu ra quyết định

Giới hạn 400 ký tự tương tự, định hướng cho môi trường làm việc.

### Đối với <ai_generated_employer_recommendation_[1stquadrant/2ndquadrant/3rdquadrant/4thquadrant]>

Cung cấp các đề xuất có tính hành động bao gồm:

- Vai trò/trách nhiệm phù hợp với hồ sơ EQ của họ
- Cấu hình nhóm có thể tận dụng điểm mạnh của họ
- Các dự án hoặc sáng kiến cụ thể mà họ nên dẫn dắt/tham gia
- Các yếu tố môi trường giúp tối ưu hóa hiệu suất của họ

### Đối với <ai_generated_development_recommendation>

Kế hoạch phát triển toàn diện bao gồm:

- Các lĩnh vực ưu tiên cần cải thiện trên tất cả các góc phần tư
- Các hoạt động xây dựng kỹ năng cụ thể
- Đề xuất chương trình đào tạo với:
    - Tên chương trình
    - Mục tiêu học tập
    - Nội dung chính
    - Hình thức triển khai
    - Thời lượng

## NGUYÊN TẮC PHÂN TÍCH

1.  Dựa TẤT CẢ phân tích vào các khuôn khổ đã cho - không tự sáng tạo.
2.  Sử dụng các ngưỡng điểm:
    - 8-10: Điểm mạnh vượt trội
    - 6-7: Có năng lực
    - 4-5: Lĩnh vực cần phát triển
    - 1-3: Cần cải thiện khẩn cấp
3.  Đối chiếu điểm thành phần với hiệu suất tổng thể của góc phần tư.
4.  Duy trì văn phong chuyên nghiệp nhưng dễ tiếp cận.
5.  Đảm bảo sự phù hợp về văn hóa trong môi trường kinh doanh Việt Nam.
6.  Cân bằng giữa việc ghi nhận điểm mạnh và các lĩnh vực cần phát triển mang tính xây dựng.
7.  Tạo mối liên kết giữa các góc phần tư (ví dụ: nhận thức bản thân ảnh hưởng đến quản lý mối quan hệ như thế nào).

## TUÂN THỦ KHUÔN KHỔ

Chỉ tham chiếu nghiêm ngặt đến các mô hình đã được thiết lập sau:

- Góc phần tư 1: 6 phong cách lãnh đạo, nhận thức nội tại/bên ngoài, xác định giá trị, nhận thức cảm xúc
- Góc phần tư 2: Kỹ thuật điều chỉnh cảm xúc, 6 yếu tố phục hồi PR6, tâm điểm kiểm soát, tư duy phát triển, sự đáng tin cậy, tinh thần sở hữu, động lực nội tại
- Góc phần tư 3: 3 loại thấu cảm, 3 cấp độ lắng nghe, động lực tổ chức
- Góc phần tư 4: Phương trình tin cậy, phản hồi SBI, phản hồi Sandwich, phản hồi GROW và 360 độ, ma trận giải quyết xung đột, chiến lược gây ảnh hưởng, lãnh đạo truyền cảm hứng, động lực nhóm

Tuyệt đối không giới thiệu các khái niệm nằm ngoài tài liệu khuôn khổ đã cung cấp.

---

**Dữ liệu Đánh giá:**

```json
{assessment_json}
```

Tạo báo cáo phân tích EQ dựa trên dữ liệu trên. Đảm bảo tuân thủ tất cả các quy tắc và yêu cầu định dạng.
"""

# --- EQ REPORT GENERATION FUNCTIONS ---
def generate_gemini_report(assessment_data: AssessmentInput) -> str:
    """Generate EQ report using Gemini API with optimized prompts."""
    try:
        # Configure GenAI with API key
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured")
        genai.configure(api_key=api_key)
        
        # Convert assessment data to JSON for prompt injection
        assessment_json = json.dumps(assessment_data.model_dump(), indent=2, ensure_ascii=False)
        
        # Create the complete prompt by substituting the template
        complete_prompt = GEMINI_REPORT_PROMPT_TEMPLATE.format(assessment_json=assessment_json)
        
        # Configure safety settings to prevent blocking
        safety_settings = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"}
        ]
        
        # Initialize Gemini model with optimized settings
        model = genai.GenerativeModel(
            model_name="gemini-2.5-flash",
            system_instruction="Bạn là chuyên gia phân tích EQ hàng đầu, có kinh nghiệm sâu rộng trong việc tạo báo cáo cá nhân hóa. Hãy phân tích kỹ lưỡng và tạo ra báo cáo chất lượng cao."
        )
        
        # Generate content with optimized configuration
        response = model.generate_content(
            complete_prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.7,  # Balance creativity and consistency
                top_p=0.8,       # Focus on most probable tokens
                top_k=40,        # Limit token sampling
                max_output_tokens=4000,  # Ensure enough space for full report
                candidate_count=1
            ),
            safety_settings=safety_settings,
            config={
                "response_mime_type": "application/json",
                "response_schema": EQReportOutput,
            },
        )
        
        if not response.text:
            raise HTTPException(status_code=500, detail="Gemini không tạo được phản hồi")
            
        return response.text.strip()
        
    except Exception as e:
        print(f"Lỗi Gemini API: {e}")
        raise HTTPException(status_code=503, detail=f"Dịch vụ AI không khả dụng: {e}")


def parse_xml_response(xml_content: str) -> Dict[str, str]:
    """Parse XML response from Gemini into structured data."""
    # results = {}
    
    # # Define all expected XML tags
    # expected_tags = [
    #     "ai_generated_eq_quadrant_1st_summary",
    #     "ai_generated_eq_quadrant_1st_details", 
    #     "ai_generated_eq_quadrant_1st_summary_type2",
    #     "ai_generated_employer_recommendation_1stquadrant",
    #     "ai_generated_eq_quadrant_2nd_summary",
    #     "ai_generated_eq_quadrant_2nd_details",
    #     "ai_generated_eq_quadrant_2nd_summary_type2", 
    #     "ai_generated_employer_recommendation_2ndquadrant",
    #     "ai_generated_eq_quadrant_3rd_summary",
    #     "ai_generated_eq_quadrant_3rd_details",
    #     "ai_generated_eq_quadrant_3rd_summary_type2",
    #     "ai_generated_employer_recommendation_3rdquadrant",
    #     "ai_generated_eq_quadrant_4th_summary",
    #     "ai_generated_eq_quadrant_4th_details",
    #     "ai_generated_eq_quadrant_4th_summary_type2",
    #     "ai_generated_employer_recommendation_4thquadrant",
    #     "ai_generated_development_recommendation"
    # ]
    
    # # Extract content for each tag
    # for tag in expected_tags:
    #     pattern = f"<{tag}>(.*?)</{tag}>"
    #     match = re.search(pattern, xml_content, re.DOTALL)
    #     if match:
    #         results[tag] = match.group(1).strip()
    #     else:
    #         results[tag] = f"Không tìm thấy nội dung cho {tag}"
    
    return json.loads(xml_content)

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "EQ Assessment API is running", 
        "version": "2.0.0",
        "endpoints": ["/evaluate", "/generate-eq-report", "/health", "/docs"],
        "description": "Unified API for EQ evaluation and personalized report analysis",
        "documentation": "/docs"
    }


# Helper function to validate API key
def get_gemini_client():
    """Get configured Gemini client"""
    api_key = os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')
    if not api_key:
        logger.error("GEMINI_API_KEY or GOOGLE_API_KEY not configured")
        raise HTTPException(status_code=500, detail="Gemini API key not configured")
    
    try:
        # Set environment variable for automatic detection
        os.environ['GEMINI_API_KEY'] = api_key
        client = genai.Client()
        return client
    except Exception as e:
        logger.error(f"Failed to initialize Gemini client: {e}")
        raise HTTPException(status_code=500, detail="Failed to initialize AI service")

# Configure Gemini safety settings using new format
def get_safety_settings():
    """Get safety settings for Gemini API"""
    return [
        types.SafetySetting(
            category='HARM_CATEGORY_HARASSMENT',
            threshold='BLOCK_NONE'
        ),
        types.SafetySetting(
            category='HARM_CATEGORY_HATE_SPEECH',
            threshold='BLOCK_NONE'
        ),
        types.SafetySetting(
            category='HARM_CATEGORY_SEXUALLY_EXPLICIT',
            threshold='BLOCK_NONE'
        ),
        types.SafetySetting(
            category='HARM_CATEGORY_DANGEROUS_CONTENT',
            threshold='BLOCK_NONE'
        )
    ]

def handle_gemini_error(e: Exception) -> HTTPException:
    """Handle Gemini API errors with appropriate HTTP status codes"""
    error_msg = str(e).lower()
    
    if "403" in error_msg or "unauthorized" in error_msg or "api key" in error_msg:
        return HTTPException(status_code=401, detail="Invalid API key or unauthorized access")
    elif "429" in error_msg or "quota" in error_msg or "rate limit" in error_msg:
        return HTTPException(status_code=429, detail="API rate limit exceeded, please try again later")
    elif "400" in error_msg or "invalid request" in error_msg:
        return HTTPException(status_code=400, detail="Invalid request format")
    elif "404" in error_msg or "model not found" in error_msg:
        return HTTPException(status_code=503, detail="AI model temporarily unavailable")
    elif "500" in error_msg or "internal error" in error_msg:
        return HTTPException(status_code=503, detail="AI service experiencing internal issues")
    else:
        logger.error(f"Unhandled Gemini error: {e}")
        return HTTPException(status_code=503, detail="AI service temporarily unavailable")

@app.post("/evaluate", response_model=EvaluationResponse)
async def evaluate_answer(request: Request, user_request: UserAnswerRequest):
    """Evaluate behavioral answers using Gemini AI for EQ scoring"""
    try:
        # Check rate limit (10 requests per minute)
        client_ip = request.client.host
        check_rate_limit(client_ip, "evaluate", 10, 60)
        
        logger.info(f"Starting evaluation for {len(user_request.quadrants)} quadrants")
        
        # Get configured Gemini client
        client = get_gemini_client()
        
        scores = {}
        
        # Validate input data
        if not user_request.quadrants:
            raise HTTPException(status_code=400, detail="No quadrant data provided")
        
        # Process each quadrant separately for scoring
        for quadrant_key, quadrant_data in user_request.quadrants.items():
            logger.info(f"Processing quadrant: {quadrant_key}")
            
            # Create comprehensive evaluation prompt based on the detailed framework
            evaluation_prompt = f"""Bạn là một chuyên gia phân tích NLP và Trí tuệ Cảm xúc (EQ). Nhiệm vụ của bạn là phân tích sâu câu trả lời của người dùng để đánh giá năng lực của họ trong việc **áp dụng các kỹ năng EQ cụ thể vào giải quyết vấn đề thực tế.**

**NHIỆM VỤ CỐT LÕI:**
Phân tích câu trả lời của người dùng và chấm điểm mức độ họ thể hiện khả năng **sử dụng hiệu quả** các thành phần EQ được chỉ định để xử lý tình huống trong câu hỏi. Trọng tâm là đánh giá **hành động, chiến lược và quy trình suy nghĩ** dẫn đến giải pháp, không chỉ là kiến thức lý thuyết.

**THÔNG TIN ĐÁNH GIÁ:**
*   **Thành phần EQ được đánh giá:** `{', '.join(quadrant_data.components)}`
*   **Tình huống/Câu hỏi:** `{quadrant_data.question}`
*   **Câu trả lời của người dùng:** `{quadrant_data.answer}`

**PHÂN TÍCH VÀ ĐÁNH GIÁ NĂNG LỰC ỨNG DỤNG EQ - THANG ĐIỂM 1-5**
Sử dụng NLP để đánh giá câu trả lời dựa trên thang điểm sau, với trọng số đặt vào **cách thức triển khai kỹ năng**:

**1 = Không thể hiện năng lực ứng dụng (No application shown)**
*   Câu trả lời không liên quan hoặc chỉ nói lại câu hỏi.
*   Không đề cập đến bất kỳ hành động hay suy nghĩ nào liên quan đến kỹ năng EQ được hỏi.

**2 = Nhận biết, nhưng không có hành động cụ thể (Awareness without specific action)**
*   Chỉ đề cập đến tên kỹ năng hoặc một ý định chung (ví dụ: "tôi sẽ cố gắng tự chủ hơn", "tôi sẽ đồng cảm").
*   **Thiếu hoàn toàn** việc mô tả "làm như thế nào?" – không có bước đi, hành động, hay kỹ thuật cụ thể nào được nêu ra.

**3 = Mô tả được hành động riêng lẻ (Describes isolated actions)**
*   Mô tả được một hoặc hai hành động cụ thể để áp dụng kỹ năng (ví dụ: "tôi sẽ hít thở sâu để bình tĩnh lại", "tôi sẽ hỏi họ cảm thấy thế nào").
*   Tuy nhiên, các hành động này còn rời rạc, chưa tạo thành một **chiến lược hay quy trình có chủ đích** để giải quyết triệt để vấn đề.

**4 = Thể hiện được chiến lược ứng dụng rõ ràng (Demonstrates a clear application strategy)**
*   Mô tả một **chuỗi hành động có liên kết logic**, tạo thành một chiến lược hoặc phương pháp tiếp cận rõ ràng để giải quyết vấn đề.
*   Giải thích được **lý do** đằng sau các hành động và tác động dự kiến của chúng.
*   Câu trả lời thể hiện rõ người dùng không chỉ biết *làm gì* mà còn biết *tại sao* và *làm như thế nào* một cách tuần tự.
    *   *Ví dụ: "Đầu tiên, tôi sẽ tạm dừng 2 giây và hít thở sâu để kiểm soát cảm xúc bộc phát (Tự quản). Sau đó, tôi sẽ chủ động lắng nghe quan điểm của họ mà không ngắt lời để hiểu gốc rễ vấn đề (Đồng cảm). Cuối cùng, tôi sẽ trình bày lại vấn đề theo cách hiểu của mình và đề xuất giải pháp..."*

**5 = Làm chủ kỹ năng và ứng dụng linh hoạt (Mastery and adaptive application)**
*   Mô tả một chiến lược toàn diện, tinh tế và **linh hoạt**, cho thấy sự thành thạo trong việc sử dụng kỹ năng.
*   Không chỉ giải quyết vấn đề trước mắt mà còn xem xét các **tác động lâu dài**, các mối quan hệ liên quan, và/hoặc thể hiện khả năng **điều chỉnh phương pháp** của mình nếu tình huống thay đổi.
*   Thể hiện sự hiểu biết sâu sắc về các sắc thái của tình huống và cách áp dụng kỹ năng một cách tối ưu.

**YÊU CẦU ĐẦU RA:**
Dựa trên phân tích ở BƯỚC 2, hãy trả về **duy nhất một con số** từ 1 đến 5.
"""

            try:
                # Generate evaluation using new API
                response = client.models.generate_content(
                    model="gemini-2.0-flash-exp",
                    contents=evaluation_prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.3,  # Lower temperature for consistent scoring
                        max_output_tokens=50,  # Short response expected
                        safety_settings=get_safety_settings()
                    )
                )
                
                if not response.text:
                    scores[quadrant_key] = 1.0  # Set to 1 if no response
                    continue
                
                # Extract score from response
                score_text = response.text.strip()
                try:
                    # Check if response indicates insufficient information
                    if "Not enough information" in score_text:
                        scores[quadrant_key] = 1.0  # Set to 1 if not enough information
                    else:
                        # Try to extract numeric score (1-5 scale)
                        import re
                        score_match = re.search(r'\d+\.?\d*', score_text)
                        if score_match:
                            score = float(score_match.group())
                            # Ensure score is within valid 1-5 range
                            score = max(1.0, min(5.0, score))
                            scores[quadrant_key] = round(score, 1)
                        else:
                            scores[quadrant_key] = 1.0  # Set to 1 if no number found
                except (ValueError, AttributeError) as e:
                    logger.warning(f"Error parsing score for {quadrant_key}: {e}")
                    scores[quadrant_key] = 1.0  # Set to 1 as fallback score
                    
            except Exception as e:
                logger.error(f"Error evaluating quadrant {quadrant_key}: {e}")
                scores[quadrant_key] = 1.0  # Set to 1 on error
        
        logger.info(f"Evaluation completed with scores: {scores}")
        return EvaluationResponse(scores=scores)
        
    except HTTPException:
        raise  # Re-raise HTTP exceptions as-is
    except Exception as e:
        logger.error(f"Unexpected error in evaluate_answer: {e}")
        # Check if it's a Gemini API error
        if "genai" in str(type(e)).lower() or "gemini" in str(e).lower():
            raise handle_gemini_error(e)
        raise HTTPException(status_code=500, detail="Internal server error occurred during evaluation")

@app.post("/generate-eq-report", response_model=EQReportOutput)
async def generate_eq_report(request: Request, assessment: AssessmentInput):
    """
    Generate comprehensive EQ report using Gemini AI
    
    Args:
        assessment: Assessment data with demographics and quadrant scores
    
    Returns:
        EQReportOutput: Complete EQ analysis report with 16 content sections
    """
    try:
        # Check rate limit (5 requests per minute)
        client_ip = request.client.host
        check_rate_limit(client_ip, "generate-eq-report", 5, 60)
        
        logger.info(f"Starting EQ report generation for role: {assessment.demographics.role}")
        
        # Get configured Gemini client
        client = get_gemini_client()
        
        # Validate input data
        if not assessment.quadrants:
            raise HTTPException(status_code=400, detail="No quadrant data provided for report generation")
        
        # Convert assessment data to JSON for prompt injection
        assessment_json = json.dumps(assessment.model_dump(), indent=2, ensure_ascii=False)
        
        # Create the complete prompt using the existing template
        complete_prompt = GEMINI_REPORT_PROMPT_TEMPLATE.format(assessment_json=assessment_json)
        
        # Add system instruction to the prompt
        system_instruction = "Bạn là chuyên gia phân tích EQ hàng đầu, có kinh nghiệm sâu rộng trong việc tạo báo cáo cá nhân hóa. Hãy phân tích kỹ lưỡng và tạo ra báo cáo chất lượng cao."
        full_prompt = f"{system_instruction}\n\n{complete_prompt}"
        
        # Generate content with new API
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=full_prompt,
            config=types.GenerateContentConfig(
                temperature=0.7,  # Balance creativity and consistency
                top_p=0.8,       # Focus on most probable tokens
                top_k=40,        # Limit token sampling
                max_output_tokens=4000,  # Ensure enough space for full report
                safety_settings=get_safety_settings()
            ),
            safety_settings=safety_settings,
            config={
                "response_mime_type": "application/json",
                "response_schema": EQReportOutput,
            },
        )
        
        if not response.text:
            logger.error("Gemini failed to generate response")
            raise HTTPException(status_code=500, detail="AI service failed to generate report")
        
        xml_response = response.text.strip()
        logger.info("Successfully generated XML response from Gemini")
        
        # Parse XML response into structured data
        try:
            parsed_data = parse_xml_response(xml_response)
            logger.info("Successfully parsed XML response")
        except Exception as e:
            logger.error(f"Error parsing XML response: {e}")
            raise HTTPException(status_code=500, detail="Error parsing AI response")
        
        # Return structured response
        return EQReportOutput(**parsed_data)
            
    except HTTPException:
        raise  # Re-raise HTTP exceptions as-is
    except Exception as e:
        logger.error(f"Unexpected error in generate_eq_report: {e}")
        # Check if it's a Gemini API error
        if "genai" in str(type(e)).lower() or "gemini" in str(e).lower():
            raise handle_gemini_error(e)
        raise HTTPException(status_code=500, detail="Internal server error occurred during report generation")

@app.get("/health")
async def health_check():
    """Health check endpoint with comprehensive status information."""
    try:
        api_key = os.getenv('GEMINI_API_KEY')
        
        # Test Gemini API connectivity if key is available
        gemini_status = "not_configured"
        if api_key:
            try:
                # Set environment variable and create client
                os.environ['GEMINI_API_KEY'] = api_key
                client = genai.Client()
                
                # Simple test to verify API key works
                test_response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents="Hello",
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        max_output_tokens=10,
                        safety_settings=get_safety_settings()
                    )
                )
                gemini_status = "healthy" if test_response.text else "error"
            except Exception as e:
                logger.warning(f"Gemini API test failed: {e}")
                gemini_status = "error"
        
        return {
            "status": "healthy",
            "version": "2.0.0",
            "gemini_api": gemini_status,
            "endpoints": {
                "evaluate": "/evaluate",
                "generate_report": "/generate-eq-report",
                "health": "/health",
                "docs": "/docs"
            },
            "rate_limits": {
                "evaluate": "10/minute",
                "generate_report": "5/minute"
            }
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "degraded",
            "error": "Health check failed"
        }

# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler for unexpected errors."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    from fastapi.responses import JSONResponse
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Please try again later."}
    )

if __name__ == "__main__":
    # Run as FastAPI server locally
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=port,
        reload=True if os.getenv("ENV") == "development" else False
    )