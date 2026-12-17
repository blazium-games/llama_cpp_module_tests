extends AutoworkTest

var _session: LlamaCppSession = null
var _tmp_dir: String = ""


func _before_each() -> void:
	note_orphan_baseline()
	_session = LlamaCppSession.new()
	add_child_autofree(_session)
	_tmp_dir = OS.get_user_data_dir().path_join("autowork_llama_cpp_session_%d" % Time.get_ticks_usec())
	DirAccess.make_dir_recursive_absolute(_tmp_dir)


func _after_each() -> void:
	if is_instance_valid(_session):
		_session.detach_model()
	_session = null
	if not _tmp_dir.is_empty() and DirAccess.dir_exists_absolute(_tmp_dir):
		var da := DirAccess.open(_tmp_dir)
		if da != null:
			da.list_dir_begin()
			var name := da.get_next()
			while not name.is_empty():
				if name != "." and name != "..":
					DirAccess.remove_absolute(_tmp_dir.path_join(name))
				name = da.get_next()
			da.list_dir_end()
		DirAccess.remove_absolute(_tmp_dir)
	_tmp_dir = ""
	free_all()
	assert_no_new_orphans("No orphan nodes should remain after LlamaCppSession test")


func test_session_api_methods_and_signals() -> void:
	assert_is(_session, "Node", "LlamaCppSession should inherit Node")

	var expected_methods := [
		"attach_model",
		"detach_model",
		"is_ready",
		"get_model",
		"get_last_error",
		"clear_context",
		"get_context_used",
		"get_context_size",
		"add_message",
		"get_messages",
		"clear_messages",
		"save_state_file",
		"load_state_file",
		"generate",
		"chat",
		"generate_async",
		"chat_async",
		"is_generating",
		"cancel_generation",
		"get_last_stats",
		"load_lora",
		"clear_loras",
	]
	for method_name in expected_methods:
		assert_has_method(_session, method_name, "LlamaCppSession should expose %s" % method_name)

	var expected_signals := [
		"generation_started",
		"token_generated",
		"generation_completed",
		"generation_failed",
		"generation_cancelled",
	]
	for sig_name in expected_signals:
		assert_has_signal(_session, sig_name, "LlamaCppSession should define signal %s" % sig_name)

	var threads: int = LlamaCppSession.get_optimal_thread_count()
	assert_ge(threads, 1, "get_optimal_thread_count should return at least 1")


func test_session_default_properties() -> void:
	assert_eq(_session.max_tokens, 512, "Default max_tokens should be 512")
	assert_almost_eq(_session.temperature, 0.7, 0.001, "Default temperature should be 0.7")
	assert_eq(_session.top_k, 40, "Default top_k should be 40")
	assert_almost_eq(_session.top_p, 0.9, 0.001, "Default top_p should be 0.9")
	assert_almost_eq(_session.min_p, 0.05, 0.001, "Default min_p should be 0.05")
	assert_almost_eq(_session.repeat_penalty, 1.1, 0.001, "Default repeat_penalty should be 1.1")
	assert_eq(_session.repeat_last_n, 64, "Default repeat_last_n should be 64")
	assert_eq(_session.seed, -1, "Default seed should be -1")
	assert_eq(_session.grammar, "", "Default grammar should be empty")
	assert_eq(_session.grammar_root, "root", "Default grammar_root should be 'root'")
	assert_eq(_session.stop_sequences.size(), 0, "Default stop_sequences should be empty")
	assert_eq(_session.system_prompt, "", "Default system_prompt should be empty")
	assert_false(_session.context_shift, "Default context_shift should be false")


func test_session_property_setters_and_clamping() -> void:
	_session.max_tokens = 0
	assert_eq(_session.max_tokens, 1, "max_tokens should clamp to >= 1")
	_session.max_tokens = 256
	assert_eq(_session.max_tokens, 256, "max_tokens should accept valid value")

	_session.temperature = -5.0
	assert_almost_eq(_session.temperature, 0.0, 0.0001, "temperature should clamp to >= 0.0")
	_session.temperature = 1.25
	assert_almost_eq(_session.temperature, 1.25, 0.0001, "temperature should accept positive value")

	_session.top_k = -10
	assert_eq(_session.top_k, 0, "top_k should clamp to >= 0")
	_session.top_k = 80
	assert_eq(_session.top_k, 80, "top_k should accept valid value")

	_session.top_p = 3.0
	assert_almost_eq(_session.top_p, 1.0, 0.0001, "top_p should clamp to <= 1.0")
	_session.top_p = -1.0
	assert_almost_eq(_session.top_p, 0.0, 0.0001, "top_p should clamp to >= 0.0")

	_session.min_p = 5.0
	assert_almost_eq(_session.min_p, 1.0, 0.0001, "min_p should clamp to <= 1.0")
	_session.min_p = -0.5
	assert_almost_eq(_session.min_p, 0.0, 0.0001, "min_p should clamp to >= 0.0")

	_session.repeat_penalty = -2.0
	assert_almost_eq(_session.repeat_penalty, 0.0, 0.0001, "repeat_penalty should clamp to >= 0.0")
	_session.repeat_last_n = -100
	assert_eq(_session.repeat_last_n, 0, "repeat_last_n should clamp to >= 0")

	_session.seed = 42
	assert_eq(_session.seed, 42)
	_session.grammar = "root ::= \"yes\" | \"no\""
	assert_eq(_session.grammar, "root ::= \"yes\" | \"no\"")
	_session.grammar_root = "answer"
	assert_eq(_session.grammar_root, "answer")
	_session.stop_sequences = PackedStringArray(["</s>", "\nUser:"])
	assert_eq(_session.stop_sequences.size(), 2)
	assert_eq(_session.stop_sequences[0], "</s>")
	_session.system_prompt = "You are concise."
	assert_eq(_session.system_prompt, "You are concise.")
	_session.context_shift = true
	assert_true(_session.context_shift)


func test_session_message_history_management() -> void:
	assert_eq(_session.get_messages().size(), 0, "Initial message history should be empty")

	_session.add_message("user", "Hello")
	_session.add_message("assistant", "Hi there")
	var msgs: Array = _session.get_messages()
	assert_eq(msgs.size(), 2, "History should contain 2 messages")
	assert_eq(msgs[0]["role"], "user")
	assert_eq(msgs[0]["content"], "Hello")
	assert_eq(msgs[1]["role"], "assistant")
	assert_eq(msgs[1]["content"], "Hi there")

	# Mutating returned copy must not alter internal history.
	msgs.push_back({"role": "user", "content": "Injected"})
	assert_eq(_session.get_messages().size(), 2, "get_messages() should return a copy")

	_session.clear_messages()
	assert_eq(_session.get_messages().size(), 0, "clear_messages() should empty history")


func test_session_unattached_error_paths() -> void:
	assert_false(_session.is_ready(), "Unattached session should not be ready")
	assert_false(_session.is_generating(), "Unattached session should not be generating")
	assert_null(_session.get_model(), "Unattached session should have null model")
	assert_eq(_session.get_context_size(), 0, "Unattached context_size should be 0")
	assert_eq(_session.get_context_used(), 0, "Unattached context_used should be 0")

	assert_ne(_session.attach_model(null, 512), OK, "attach_model(null) should fail")
	assert_ne(_session.get_last_error(), "", "attach_model(null) should set last_error")

	var unloaded_model := LlamaCppModel.new()
	assert_ne(_session.attach_model(unloaded_model, 512), OK, "attach_model(unloaded) should fail")
	assert_ne(_session.get_last_error(), "", "attach_model(unloaded) should set last_error")

	assert_eq(_session.generate("Hello"), "", "generate() when unattached should return empty string")
	assert_eq(_session.chat([]), "", "chat() when unattached should return empty string")
	assert_eq(_session.generate_async("Hello"), -1, "generate_async() when unattached should return -1")
	assert_eq(_session.chat_async([]), -1, "chat_async() when unattached should return -1")
	assert_ne(_session.get_last_error(), "", "Unattached generation should populate last_error")

	var state_path := _tmp_dir.path_join("state.bin")
	assert_eq(_session.save_state_file(state_path), ERR_UNCONFIGURED, "save_state_file when unattached should return ERR_UNCONFIGURED")
	assert_eq(_session.load_state_file(state_path), ERR_UNCONFIGURED, "load_state_file when unattached should return ERR_UNCONFIGURED")
	assert_eq(_session.load_lora(_tmp_dir.path_join("missing.gguf")), ERR_UNCONFIGURED, "load_lora when unattached should return ERR_UNCONFIGURED")

	# No-op safety calls
	_session.clear_context()
	_session.clear_loras()
	_session.cancel_generation()
	_session.detach_model()

	var stats: Dictionary = _session.get_last_stats()
	for key in ["prompt_tokens", "generated_tokens", "reused_tokens", "time_ms", "tokens_per_second", "finish_reason", "context_used"]:
		assert_has(stats, key, "get_last_stats() should include key '%s'" % key)
