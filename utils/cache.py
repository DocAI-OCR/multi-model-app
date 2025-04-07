import diskcache as dc
cache = dc.Cache('./task_cache')

class DiskCache:

    def add_record(task_id, text, pdf_bytes,TTL=600):
        # Store a dictionary with text and PDF bytes
        cache.set(task_id, {'ocr_results': text, 'pdf_bytes': pdf_bytes}, expire=TTL)  # TTL = 600s (10 minutes)

    def get_record(task_id):
        try:
            record = cache.get(task_id)
        except:
            return None
        return record

    def delete_record(task_id):
        if task_id in cache:
            del cache[task_id]
