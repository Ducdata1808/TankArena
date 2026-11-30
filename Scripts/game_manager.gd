class_name GameManager

static var final_survival_time: float = 0.0
static var winner_name: String = "Player 1"

static func format_time(seconds: float) -> String:
	var total_seconds: int = int(seconds)
	var mins: int = total_seconds / 60
	var secs: int = total_seconds % 60
	return "%02d:%02d" % [mins, secs]
