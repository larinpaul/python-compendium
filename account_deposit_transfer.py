from decimal import Decimal, InvalidOperation
from datetime import datetime


def create_account(owner: str, initial_deposit: Decimal) -> dict:
    """Create a new bank account dictionary with a transaction log."""
    return {
        "owner": owner,
        "balance": initial_deposit,
        "history": [
            f"[{datetime.now().strftime('%H:%M:%S')}] Opened account with +{initial_deposit:.2f}"
        ],
    }


def deposit(account: dict, amount: Decimal) -> None:
    if amount <= Decimal("0"):
        raise ValueError("Deposit amount must be positive.")
    account["balance"] += amount
    account["history"].append(
        f"[{datetime.now().strftime('%H:%M:%S')}] Deposit:  +{amount:.2f}"
    )


def withdraw(account: dict, amount: Decimal) -> None:
    if amount <= Decimal("0"):
        raise ValueError("Withdrawal amount must be positive.")
    if amount > account["balance"]:
        raise ValueError("Insufficient funds.")
    account["balance"] -= amount
    account["history"].append(
        f"[{datetime.now().strftime('%H:%M:%S')}] Withdraw: -{amount:.2f}"
    )


def transfer(sender: dict, receiver: dict, amount: Decimal) -> None:
    """Move money between two accounts safely."""
    withdraw(sender, amount)
    deposit(receiver, amount)


def parse_money(raw_input: str) -> Decimal:
    """Convert user text into a safe 2-decimal currency value."""
    try:
        value = Decimal(raw_input.strip())
        return value.quantize(Decimal("0.01"))
    except InvalidOperation:
        raise ValueError("Please enter a valid number (e.g., 150.50).")


def main() -> None:
    checking = create_account("Main Checking", Decimal("1000.00"))
    savings = create_account("Savings Vault", Decimal("2500.00"))

    while True:
        print("\n=== MINI BANKING TERMINAL ===")
        print(f"Checking: {checking['balance']:.2f} | Savings: {savings['balance']:.2f}")
        print("1. Deposit to Checking")
        print("2. Withdraw from Checking")
        print("3. Transfer Checking -> Savings")
        print("4. View Checking Statement")
        print("5. Exit")

        choice = input("Choose an option (1-5): ").strip()

        try:
            if choice == "1":
                amt = parse_money(input("Amount to deposit: "))
                deposit(checking, amt)
                print(f"Deposited {amt:.2f}.")

            elif choice == "2":
                amt = parse_money(input("Amount to withdraw: "))
                withdraw(checking, amt)
                print(f"Withdrew {amt:.2f}.")

            elif choice == "3":
                amt = parse_money(input("Amount to transfer to Savings: "))
                transfer(checking, savings, amt)
                print(f"Transferred {amt:.2f} to Savings.")

            elif choice == "4":
                print("\n--- Checking Statement ---")
                for entry in checking["history"]:
                    print(entry)

            elif choice == "5":
                print("Session closed.")
                break

            else:
                print("Invalid choice. Pick 1-5.")

        except ValueError as err:
            print(f"Transaction rejected: {err}")


if __name__ == "__main__":
    main()
