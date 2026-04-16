from pypdf import PdfReader

#to read pdf files
#the text var will have all the data from the pdf
def text_extractor(location):
    reader = PdfReader(location)
    text=""
    for page in reader.pages:
        text += page.extract_text()
    return text

def prepare_chunks(chunks, max_chars=500):
    final_chunks = []

    for c in chunks:
        section = c["section"]
        content = c["content"]

        # If content is small → keep as one
        if len(content) <= max_chars:
            final_chunks.append(
                f"search_document: Resume Section - {section}. {content}"
            )
        else:
            # Split large content
            for i in range(0, len(content), max_chars):
                sub_chunk = content[i:i+max_chars]
                
                final_chunks.append(
                    f"search_document: Resume Section - {section}. {sub_chunk}"
                )

    return final_chunks

import re
def chunk_by_headings(text):
    headings= [
        "EXPERIENCE",
        "PROJECTS",
        "EDUCATION",
        "CERTIFICATIONS",
        "TECHNICAL SKILLS",
        "ACHIEVEMENTS & ACTIVITIES"
    ]

    # Create regex pattern for headings
    pattern = r'(?=^(?:' + '|'.join(headings) + r')\s*$)'

    # Split text based on headings
    sections = re.split(pattern, text, flags=re.IGNORECASE | re.MULTILINE)

    chunks = []

    for section in sections:
        section = section.strip()
        if not section:
            continue

        # Extract heading
        match = re.match(r'^(.*?)\n', section)
        if match:
            heading = match.group(1).strip().upper()
            content = section[len(match.group(0)):].strip()
        else:
            heading = "UNKNOWN"
            content = section

        chunks.append({
            "section": heading,
            "content": content
        })

    return chunks

