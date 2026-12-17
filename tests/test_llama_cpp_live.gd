extends AutoworkTest

var _model: LlamaCppModel = null
var _session: LlamaCppSession = null
var _embeddings: LlamaCppEmbeddings = null


func _before_each() -> void:
	note_orphan_baseline()


func _after_each() -> void:
	if is_instance_valid(_session):
		_session.detach_model()
	_session = null
	if _embeddings != null:
		_embeddings.detach_model()
		_embeddings = null
	if _model != null:
		_model.unload()
		_model = null
	free_all()
	assert_no_new_orphans("No orphan nodes should remain after live LlamaCpp test")


func _get_live_env() -> Dictionary:
	return {
		"lib": OS.get_environment("LLAMA_CPP_LIB"),
		"model": OS.get_environment("LLAMA_CPP_MODEL"),
	}


func _ensure_live_runtime(require_model: bool) -> Dictionary:
	var env := _get_live_env()
	if env["lib"].is_empty():
		pending("Set LLAMA_CPP_LIB (and LLAMA_CPP_MODEL) to run live llama.cpp runtime tests")
		return {}
	if require_model and env["model"].is_empty():
		pending("Set LLAMA_CPP_MODEL to run live llama.cpp model/session tests")
		return {}

	var singleton = Engine.get_singleton("LlamaCpp")
	if not singleton.is_library_loaded():
		var err: int = singleton.load_library(env["lib"])
		if err != OK:
			fail_test("Failed to load LLAMA_CPP_LIB '%s': %s" % [env["lib"], singleton.get_last_error()])
			return {}
	return env


func test_live_library_load_and_capabilities() -> void:
	var env := _ensure_live_runtime(false)
	if env.is_empty():
		return

	var singleton = Engine.get_singleton("LlamaCpp")
	assert_true(singleton.is_library_loaded(), "Runtime library should be loaded")
	assert_ne(singleton.get_loaded_library_path(), "", "Loaded library path should be non-empty")
	assert_ne(singleton.get_system_info(), "", "System info should be non-empty")
	assert_ge(singleton.get_max_devices(), 1, "At least 1 device should be supported")
	var devices: Array = singleton.get_available_devices()
	assert_ge(devices.size(), 1, "At least 1 compute device should be reported")
	var diag: Dictionary = singleton.validate_runtime()
	assert_true(bool(diag.get("loaded", false)), "validate_runtime() should report loaded == true")


func test_live_model_load_and_tokenize_roundtrip() -> void:
	var env := _ensure_live_runtime(true)
	if env.is_empty():
		return

	_model = LlamaCppModel.new()
	var err: int = _model.load_from_file(env["model"], 0)
	assert_eq(err, OK, "load_from_file should succeed: %s" % _model.get_last_error())
	assert_true(_model.is_loaded(), "Model should report is_loaded() == true")
	assert_gt(_model.get_vocab_size(), 0, "Vocab size should be > 0")
	assert_gt(_model.get_embedding_size(), 0, "Embedding size should be > 0")
	assert_gt(_model.get_layer_count(), 0, "Layer count should be > 0")
	assert_gt(_model.get_train_context_size(), 0, "Train context size should be > 0")

	var info: Dictionary = _model.get_model_info()
	assert_has(info, "metadata", "model_info should include metadata")
	assert_gt(int(info.get("n_params", 0)), 0, "n_params should be > 0")

	var prompt := "Hello Blazium"
	var tokens: PackedInt32Array = _model.tokenize(prompt, false, false)
	assert_gt(tokens.size(), 0, "tokenize() should produce tokens")
	var decoded: String = _model.detokenize(tokens, true, false)
	assert_string_contains(decoded, "Blazium", "detokenize() should round-trip text")


func test_live_session_generate_sync_and_async() -> void:
	var env := _ensure_live_runtime(true)
	if env.is_empty():
		return

	_model = LlamaCppModel.new()
	assert_eq(_model.load_from_file(env["model"], 0), OK, "Model load failed: %s" % _model.get_last_error())

	_session = LlamaCppSession.new()
	add_child_autofree(_session)
	assert_eq(_session.attach_model(_model, 256, 64), OK, "attach_model failed: %s" % _session.get_last_error())
	assert_true(_session.is_ready(), "Session should be ready after attach_model")
	assert_ge(_session.get_context_size(), 256, "Context size should be >= 256")

	_session.max_tokens = 8
	_session.temperature = 0.0
	_session.seed = 42

	var out: String = _session.generate("Once upon a time")
	assert_typeof(out, TYPE_STRING, "generate() should return String")
	var stats: Dictionary = _session.get_last_stats()
	assert_gt(int(stats.get("prompt_tokens", 0)), 0, "Stats should record prompt_tokens > 0")
	assert_gt(_session.get_context_used(), 0, "KV cache should hold tokens after generate()")

	watch_signals(_session)
	var req_id: int = _session.generate_async("The sky is")
	assert_gt(req_id, 0, "generate_async() should return positive request_id")
	var completed: bool = await wait_for_signal(_session.generation_completed, 30.0, "Async generation should complete")
	assert_true(completed, "generation_completed signal should be emitted")
	assert_signal_emitted(_session, "generation_started", "generation_started should be emitted")


func test_live_session_chat_and_cancel() -> void:
	var env := _ensure_live_runtime(true)
	if env.is_empty():
		return

	_model = LlamaCppModel.new()
	assert_eq(_model.load_from_file(env["model"], 0), OK, "Model load failed: %s" % _model.get_last_error())

	_session = LlamaCppSession.new()
	add_child_autofree(_session)
	assert_eq(_session.attach_model(_model, 256, 64), OK, "attach_model failed: %s" % _session.get_last_error())

	if not _model.get_chat_template().is_empty():
		_session.max_tokens = 6
		_session.temperature = 0.0
		_session.add_message("user", "Say hi.")
		var reply: String = _session.chat([])
		assert_typeof(reply, TYPE_STRING, "chat() should return String")

	_session.max_tokens = 128
	watch_signals(_session)
	var req_id: int = _session.generate_async("Count slowly from one to one hundred:")
	assert_gt(req_id, 0, "generate_async() should queue request")
	_session.cancel_generation()
	var finished: bool = await wait_until(func() -> bool: return not _session.is_generating(), 15.0, "Session should become idle after cancel")
	assert_true(finished, "Session should stop generating after cancel_generation()")


func test_live_embeddings() -> void:
	var env := _ensure_live_runtime(true)
	if env.is_empty():
		return

	_model = LlamaCppModel.new()
	assert_eq(_model.load_from_file(env["model"], 0), OK, "Model load failed: %s" % _model.get_last_error())

	_embeddings = LlamaCppEmbeddings.new()
	var err: int = _embeddings.attach_model(_model, 256, 0, LlamaCpp.POOLING_MEAN)
	if err != OK:
		pending("Configured LLAMA_CPP_MODEL does not support embedding context: %s" % _embeddings.get_last_error())
		return

	assert_true(_embeddings.is_ready(), "Embeddings should be ready")
	assert_gt(_embeddings.get_embedding_size(), 0, "Embedding size should be > 0")
	var v1: PackedFloat32Array = _embeddings.embed("hello world", true)
	var v2: PackedFloat32Array = _embeddings.embed("hello world", true)
	assert_eq(v1.size(), _embeddings.get_embedding_size(), "Embedding vector length should match embedding_size")
	assert_almost_eq(LlamaCppEmbeddings.cosine_similarity(v1, v2), 1.0, 0.001, "Identical input should have cosine similarity ~1.0")
