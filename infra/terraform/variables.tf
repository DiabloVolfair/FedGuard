variable "region" {
  description = "AWS region. ap-south-1 = Mumbai."
  type        = string
  default     = "ap-south-1"
}

variable "aws_profile" {
  description = "AWS CLI profile with the fedguard-terraform user's keys (aws configure --profile fedguard)."
  type        = string
  default     = "fedguard"
}

variable "project" {
  description = "Name used for every resource."
  type        = string
  default     = "fedguard"
}

variable "alert_email" {
  description = "Gets the billing alerts and server alarms (confirm the email AWS sends you)."
  type        = string
}

variable "github_repo" {
  description = "GitHub repository allowed to deploy, as owner/name."
  type        = string
  default     = "DiabloVolfair/FedGuard"
}

variable "instance_type" {
  description = "EC2 size for the whole Docker stack. m7i-flex.large = 2 vCPU, 8 GB RAM, allowed on the AWS Free plan (t3.large is not)."
  type        = string
  default     = "m7i-flex.large"
}

variable "disk_gb" {
  description = "EC2 disk size (image, datasets, results)."
  type        = number
  default     = 30
}

variable "db_instance_class" {
  description = "RDS PostgreSQL size."
  type        = string
  default     = "db.t4g.micro"
}

variable "domain" {
  description = "Your own domain for the dashboard (point its A record at the server's IP). Empty = free <ip>.sslip.io name."
  type        = string
  default     = ""
}

variable "monthly_budget_usd" {
  description = "Billing alert: you get emails at 50%, 80% and 100% of this amount per month."
  type        = number
  default     = 20
}

variable "bank_cidrs" {
  description = "Networks allowed to reach the Flower server (port 8080, TLS) from outside AWS, e.g. [\"1.2.3.4/32\"] for your laptop. Empty = closed."
  type        = list(string)
  default     = []
}

variable "create_github_oidc_provider" {
  description = "Set false if this AWS account already has the GitHub Actions OIDC provider."
  type        = bool
  default     = true
}
