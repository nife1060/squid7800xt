// TigerStyle Muse Glimmer 1.5 Tokenizer & Chat Template Renderer
// Wraps the zero-malloc o200k_base BPE tokenizer (tokenizer.zig) with exact Muse Glimmer 1.5
// chat_template.jinja formatting (Reasoning strength 8/32/256/512, recipients self/commentary/user,
// and <atem:function_calls> tool calling).

const std = @import("std");
const mc = @import("muse_constants.zig");
const tiger = @import("tiger.zig");
const tokenizer_mod = @import("tokenizer.zig");

pub const MuseTokenizer = struct {
    base: tokenizer_mod.Tokenizer = .{},

    pub fn load(self: *MuseTokenizer, model_dir: []const u8) bool {
        return self.base.load(model_dir);
    }

    pub fn deinit(self: *MuseTokenizer) void {
        self.base.deinit();
    }

    pub fn encode_into(
        self: *const MuseTokenizer,
        text: []const u8,
        parse_special: bool,
        scratch: *tokenizer_mod.TokenizerScratch,
        out_ids: []i32,
    ) usize {
        return self.base.encode_into(text, parse_special, scratch, out_ids);
    }

    pub fn decode_token_bytes(self: *const MuseTokenizer, token_id: i32, skip_special: bool) []const u8 {
        return self.base.decode_token_bytes(token_id, skip_special);
    }

    pub fn effort_to_strength(effort: []const u8) []const u8 {
        if (std.mem.eql(u8, effort, "low") or std.mem.eql(u8, effort, "none") or std.mem.eql(u8, effort, "off")) return "8";
        if (std.mem.eql(u8, effort, "medium")) return "32";
        if (std.mem.eql(u8, effort, "high")) return "256";
        return "512"; // xhigh default
    }

    pub fn write_escaped(w: *tiger.ByteWriter, s: []const u8) void {
        var i: usize = 0;
        while (i < s.len) {
            if (i + 1 < s.len and s[i] == '<' and s[i + 1] == '|') {
                w.append_slice("< |");
                i += 2;
            } else if (i + 7 <= s.len and std.mem.eql(u8, s[i .. i + 7], "<image>")) {
                w.append_slice("< image>");
                i += 7;
            } else if (i + 7 <= s.len and std.mem.eql(u8, s[i .. i + 7], "<video>")) {
                w.append_slice("< video>");
                i += 7;
            } else {
                w.append_byte(s[i]);
                i += 1;
            }
        }
    }

    /// Renders a single-turn user prompt matching models/muse-glimmer-1.5-nvfp4/chat_template.jinja exactly.
    pub fn render_single_user_prompt(w: *tiger.ByteWriter, user_text: []const u8, effort: []const u8) void {
        const strength = effort_to_strength(effort);
        w.append_slice("<|begin_of_text|><|start|>system<|message|>");
        w.append_slice("You are an open source large language model trained by Meta Superintelligence Labs\n\n");
        w.append_slice("Knowledge cutoff: 2026-02-28.\n\n");
        w.append_slice("Reasoning strength: ");
        w.append_slice(strength);
        w.append_slice(".\n\n");
        w.append_slice("Use the appropriate recipient for each message:\n\n");
        w.append_slice("- \"self\": private reasoning and tool planning.\n");
        w.append_slice("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
        w.append_slice("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n");
        w.append_slice("# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>");
        w.append_slice("<|start|>user<|message|>");
        write_escaped(w, user_text);
        w.append_slice("<|eot|><|start|>assistant");
    }
};
